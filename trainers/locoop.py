import os.path as osp

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler

from clip_w_local import clip
from clip_w_local.simple_tokenizer import SimpleTokenizer as _Tokenizer
import numpy as np
from tqdm import tqdm
from PIL import Image
from clip_w_local.simple_tokenizer import SimpleTokenizer as _Tokenizer
from clip_w_local.clip import tokenize
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
_tokenizer = _Tokenizer()
softmax = nn.Softmax(dim=1).cuda()


def entropy_select_topk(p, top_k, label, num_of_local_feature):
    """
    Extract non-Top-K regions and calculate entropy.
    """
    label_repeat = label.repeat_interleave(num_of_local_feature)
    p = F.softmax(p, dim=-1)
    pred_topk = torch.topk(p, k=top_k, dim=1)[1]
    contains_label = pred_topk.eq(torch.tensor(label_repeat).unsqueeze(1)).any(dim=1)
    selected_p = p[~contains_label]

    if selected_p.shape[0] == 0:
        return torch.tensor([0]).cuda()
    return -torch.mean(torch.sum(selected_p * torch.log(selected_p+1e-5), 1))

def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict())

    return model


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x, _, _, _ = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x


class PromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.TRAINER.LOCOOP.N_CTX
        ctx_init = cfg.TRAINER.LOCOOP.CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init

        else:
            # random initialization
            if cfg.TRAINER.LOCOOP.CSC:
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        self.class_token_position = cfg.TRAINER.LOCOOP.CLASS_TOKEN_POSITION

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        if self.class_token_position == "end":
            prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    ctx,     # (n_cls, n_ctx, dim)
                    suffix,  # (n_cls, *, dim)
                ],
                dim=1,
            )

        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i_half1 = ctx[i : i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i : i + 1, half_n_ctx:, :]
                prompt = torch.cat(
                    [
                        prefix_i,     # (1, 1, dim)
                        ctx_i_half1,  # (1, n_ctx//2, dim)
                        class_i,      # (1, name_len, dim)
                        ctx_i_half2,  # (1, n_ctx//2, dim)
                        suffix_i,     # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i = ctx[i : i + 1, :, :]
                prompt = torch.cat(
                    [
                        prefix_i,  # (1, 1, dim)
                        class_i,   # (1, name_len, dim)
                        ctx_i,     # (1, n_ctx, dim)
                        suffix_i,  # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        else:
            raise ValueError

        return prompts


class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = PromptLearner(cfg, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

    def forward(self, image):
        image_features, local_image_features = self.image_encoder(image.type(self.dtype))

        prompts = self.prompt_learner()
        tokenized_prompts = self.tokenized_prompts
        text_features = self.text_encoder(prompts, tokenized_prompts)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        local_image_features = local_image_features / local_image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()

        logits = logit_scale * image_features @ text_features.t()
        logits_local = logit_scale * local_image_features @ text_features.T

        return logits, logits_local


@TRAINER_REGISTRY.register()
class LoCoOp(TrainerX):
    """Local regularized Context Optimization (LoCoOp).
    """

    def check_cfg(self, cfg):
        assert cfg.TRAINER.LOCOOP.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        self.lambda_value = cfg.lambda_value
        self.top_k = cfg.topk

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)

        if cfg.TRAINER.LOCOOP.PREC == "fp32" or cfg.TRAINER.LOCOOP.PREC == "amp":
            # CLIP's default precision is fp16
            clip_model.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model)
        
        clip_model = clip_model.to(self.device)
        self.dtype = clip_model.dtype
        self.logit_scale = clip_model.logit_scale
        self.id_prompts = self.get_id_prompt(classnames, clip_model)  # 只运行一次
        cfg = self.cfg
        self.clip_model = load_clip_to_cpu(cfg)
        self.clip_model = self.clip_model.to(self.device)
        self.dtype = self.clip_model.dtype
        self.logit_scale = self.clip_model.logit_scale
        classnames = self.dm.dataset.classnames

        print("Turning off gradients in both the image and the text encoder")
        for name, param in self.model.named_parameters():
            if "prompt_learner" not in name:
                param.requires_grad_(False)

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model.prompt_learner, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        # NOTE: only give prompt_learner to the optimizer
        self.optim = build_optimizer(self.model.prompt_learner, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("prompt_learner", self.model.prompt_learner, self.optim, self.sched)

        self.scaler = GradScaler() if cfg.TRAINER.LOCOOP.PREC == "amp" else None

        # Note that multi-gpu training could be slow because CLIP's size is
        # big, which slows down the copy operation in DataParallel
        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

    @torch.no_grad()       
    def get_id_prompt(self, classnames, clip_model):
        select_prompts_in_list = []
        for label in classnames:
            openai_imagenet_template = [lambda c: f'a photo of a {c}.']
            select_prompts_in = [func(label) for func in openai_imagenet_template]
            text_inputs = tokenize(select_prompts_in).cuda()
            select_prompts_in = clip_model.encode_text(text_inputs)
            select_prompts_in_list.append(select_prompts_in)
        select_prompts_in_list = torch.cat(select_prompts_in_list, dim=0)
        prompts = select_prompts_in_list / select_prompts_in_list.norm(dim=-1, keepdim=True)
        prompts = prompts.cuda()
        return prompts
    
    @torch.no_grad() 
    def compute_logit(self, image, prompts, clip_model):   
        image_features, local_image_features = clip_model.encode_image(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        local_image_features = local_image_features / local_image_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()

        logits_clip = logit_scale * image_features @ prompts.t()
        logits_local_clip = logit_scale * local_image_features @ prompts.T
        return logits_clip, logits_local_clip
        
    # @torch.no_grad()        
    # def before_epoch(self):
    #     self.patch_ood_score = []
    #     for self.batch_idx, batch in tqdm(enumerate(self.train_loader_x)):
    #         image, label = self.parse_batch_train(batch)
    #         output, output_local = self.model(image)
    #         logit_scale = self.logit_scale.exp()
    #         #output_clip, output_local = self.compute_logit(image, self.id_prompts, self.clip_model)
    #         batch_size, num_of_local_feature = output_local.shape[0], output_local.shape[1]
    #         output_local = output_local.view(batch_size * num_of_local_feature, -1)

    #         MCM_clip_score = self.ood_uncertainty(output_local, "MCM", False)
    #         self.patch_ood_score.append(MCM_clip_score) 
    #     self.patch_ood_score = torch.cat(self.patch_ood_score)
    #     self.patch_ood_score_min = torch.min(self.patch_ood_score)
    #     self.patch_ood_score_max = torch.max(self.patch_ood_score)
        
    #     self.draw_score(self.patch_ood_score, "all_patch_entropy.png")
        
    def nomalization(self, score):
        score = (score-self.patch_ood_score_min) / \
            (self.patch_ood_score_max - self.patch_ood_score_min)
        return score
    
    def draw_score(self, score, name):
        sns.set_style("whitegrid")
        plt.figure(figsize=(10, 6))
        sns.kdeplot(score.cpu().detach().numpy(), fill=True, color='skyblue', alpha=0.6)
        plt.title('Density Plot', fontsize=15)
        plt.xlabel('Value', fontsize=12)
        plt.ylabel('Density', fontsize=12)

        # 显示图形
        plt.savefig(name)
    
    def compute_global_loss(self, output, label):
        label_onehot = F.one_hot(label, num_classes=self.num_classes)
        loss_global  = -torch.sum(label_onehot * F.log_softmax(output, dim=1), dim=1)
        loss_global = loss_global.mean()
        return loss_global
        
    def ood_uncertainty(self, output_local, method = "MCM", nomalization=True):
        
        ood_score = 0
        if method == "entropy":
            output_local = F.softmax(output_local,dim=1)
            ood_score = -torch.sum(output_local * torch.log(output_local+1e-5),dim=1)
            if nomalization == True:
                ood_score = self.nomalization(ood_score)
        elif method == "MCM":
            # ood_score = torch.max(output_local/self.logit_scale.exp(), dim=1)[0]
            output_local = F.softmax(output_local,dim=1)
            ood_score = torch.max(output_local, dim=1)[0]
            
            if nomalization == True:
                ood_score = self.nomalization(ood_score)
            
        return ood_score
    
    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)
        
        # ---- 初始化参数 ---- #
        logit_scale = self.logit_scale.exp()

        # ---- 计算global 损失 ---- #
        output, output_local = self.model(image)
        output_clip, output_local_clip = self.compute_logit(image, self.id_prompts, self.clip_model)
        batch_size, num_of_local_feature = output_local.shape[0], output_local.shape[1]
        output_local_clip = output_local_clip.view(batch_size * num_of_local_feature, -1)
        output_local = output_local.view(batch_size * num_of_local_feature, -1)
        
        loss_global = self.compute_global_loss(output, label)
            
        # ---- 初始化均匀分布和one-hot分布 ---- #
        label_onehot = F.one_hot(label, num_classes=self.num_classes)
        label_onehot_expanded = label_onehot.repeat_interleave(num_of_local_feature, dim=0)
        U = torch.ones((batch_size * num_of_local_feature, self.num_classes))*(1/self.num_classes)
        U = U.to(self.device) #torch.Size([6272, 1000])
        
        # ---- 计算logit的softmax ---- #
        output = F.softmax(output,dim=1)
        output_clip = F.softmax(output_clip,dim=1)
        output_local = F.softmax(output_local,dim=1)
        output_local_clip = F.softmax(output_local_clip,dim=1)
        
        # ---- 获取id和ood的mask ---- #
        label_repeat = label.repeat_interleave(num_of_local_feature)
        pred_topk_id = torch.topk(output_local, k=200, dim=1)[1]  
        contains_label_id = pred_topk_id.eq(torch.tensor(label_repeat).unsqueeze(1)).any(dim=1)

        pred_topk_ood = torch.topk(-output_local, k=800, dim=1)[1]  
        contains_label_ood = pred_topk_ood.eq(torch.tensor(label_repeat).unsqueeze(1)).any(dim=1)

        # ---- 获取id和ood的g和f的output ---- #
        output_local_id = output_local[contains_label_id,:]
        output_local_near_ood = output_local[contains_label_ood,:]
        output_local_clip_id = output_local_clip[contains_label_id,:]
        output_local_clip_near_ood = output_local_clip[contains_label_ood,:] #torch.Size([2669, 1000])
        
        label_onehot_expanded = label_onehot_expanded[contains_label_id]
        U_ood = U[contains_label_ood]
        U_nearood = U[contains_label_ood]
        
        # ---- 获取ood的g和f和u的kl ---- #
        #l_u =  -torch.sum(U_nearood * torch.log(U_nearood+1e-6) - U_nearood * torch.log(output_local_near_ood+1e-6), dim=1)
        l_u = torch.sum(torch.abs(U_nearood-output_local_near_ood), dim=1)
        #l_fg =  -torch.sum(output_local_clip_near_ood * torch.log(output_local_clip_near_ood+1e-6) - output_local_clip_near_ood * torch.log(output_local_near_ood+1e-6), dim=1)
        l_fg = torch.sum(torch.abs(output_local_clip_near_ood-output_local_near_ood), dim=1)
        l_u = l_u #torch.Size([2669])
        l_fg = l_fg
        l = torch.cat([l_u.unsqueeze(1), l_fg.unsqueeze(1)],dim=1)
        u_near_ood = F.softmax(l)[:,0]
        print("u_ood: ", u_near_ood.mean())


        u_near_ood = u_near_ood.unsqueeze(1)  # [2669] -> [2669, 1]
        label_local_near_ood = U_nearood*(1.0-u_near_ood)+u_near_ood*output_local_clip_near_ood 
        #loss_local_near_ood =  torch.sum(label_local_near_ood * torch.log(label_local_near_ood+1e-6) - label_local_near_ood * torch.log(output_local_near_ood+1e-6), dim=1).mean()  
        loss_local_near_ood = -torch.sum(label_local_near_ood * torch.log(output_local_near_ood+1e-6), dim=1).mean() 
        
        n = u_near_ood.shape[0]
        u_near_ood = u_near_ood.squeeze(-1)
        l_fg = l_fg.squeeze(-1)
        l_u = l_u.squeeze(-1)

        u_near_ood_mean = u_near_ood.mean()
        l_fg_mean = l_fg.mean()
        l_u_mean = l_u.mean()
        cov1 = ((u_near_ood - u_near_ood_mean) * (l_fg - l_fg_mean)).sum() / (n - 1)
        cov2 = ((u_near_ood - u_near_ood_mean) * (l_u - l_u_mean)).sum() / (n - 1)
        loss3 = cov1-cov2+l_fg_mean-0.6
        print(loss3)
        loss3 = torch.relu(loss3)
        loss = loss_global+0.1*loss_local_near_ood+10*loss3# + self.lambda_value * loss_en

        self.model_backward_and_update(loss)

        loss_summary = {
            "loss": loss.item(),
            "loss_1": loss_global.item(),
            "loss_2": loss_local_near_ood.item(),
            "loss_3": loss3.item(),
            "acc": compute_accuracy(output, label)[0].item(),
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary

    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()

        # By default, the best model is loaded
        model_file = "model-best.pth.tar"

        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]

            # Ignore fixed token vectors
            if "token_prefix" in state_dict:
                del state_dict["token_prefix"]

            if "token_suffix" in state_dict:
                del state_dict["token_suffix"]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            # set strict=False
            self._models[name].load_state_dict(state_dict, strict=False)

    @torch.no_grad()
    def test(self, split=None):
        """A generic testing pipeline."""
        self.set_model_mode("eval")
        self.evaluator.reset()

        if split is None:
            split = self.cfg.TEST.SPLIT

        if split == "val" and self.val_loader is not None:
            data_loader = self.val_loader
        else:
            split = "test"  # in case val_loader is None
            data_loader = self.test_loader

        print(f"Evaluate on the *{split}* set")

        for batch_idx, batch in enumerate(tqdm(data_loader)):
            input, label = self.parse_batch_test(batch)
            output = self.model_inference(input)
            if len(output) == 2:
                output = output[0]
            self.evaluator.process(output, label)

        results = self.evaluator.evaluate()

        for k, v in results.items():
            tag = f"{split}/{k}"
            self.write_scalar(tag, v, self.epoch)

        return list(results.values())[0]

    @torch.no_grad()
    def test_ood(self, data_loader, T):
        """Test-time OOD detection pipeline."""
        to_np = lambda x: x.data.cpu().numpy()
        concat = lambda x: np.concatenate(x, axis=0)

        self.set_model_mode("eval")
        self.evaluator.reset()

        glmcm_score = []
        mcm_score = []
        for batch_idx, (images, labels, *id_flag) in enumerate(tqdm(data_loader)):
            images = images.cuda()
            output, output_local = self.model_inference(images)
            output /= 100.0
            output_local /= 100.0
            smax_global = to_np(F.softmax(output/T, dim=-1))
            smax_local = to_np(F.softmax(output_local/T, dim=-1))
            mcm_global_score = -np.max(smax_global, axis=1)
            mcm_local_score = -np.max(smax_local, axis=(1, 2))
            mcm_score.append(mcm_global_score)
            glmcm_score.append(mcm_global_score+mcm_local_score)

        return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(glmcm_score)[:len(data_loader.dataset)].copy()

    @torch.no_grad()
    def test_visualize(self, img_path, label):
        """code for visualization results"""
        self.set_model_mode("eval")
        self.evaluator.reset()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = clip.load("ViT-B/16", device=device)

        image = preprocess(Image.open(img_path)).unsqueeze(0).to(device)
        output, output_local = self.model_inference(image)

        num_regions = output_local.shape[1]
        label = torch.tensor(label).cuda()
        label_repeat = label.repeat_interleave(num_regions)
        output_local = F.softmax(output_local, dim=-1)
        print(output_local)

        output_local = output_local.view(num_regions, -1)

        # -----top 200--------
        pred_topk = torch.topk(output_local, k=200, dim=1)[1]
        contains_label = pred_topk.eq(torch.tensor(label_repeat).unsqueeze(1)).any(dim=1)

        return contains_label
