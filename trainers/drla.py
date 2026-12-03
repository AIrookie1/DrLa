import os.path as osp

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from PIL import Image
from tqdm import tqdm

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler

from clip_w_local import clip
from clip_w_local.simple_tokenizer import SimpleTokenizer as _Tokenizer


_tokenizer = _Tokenizer()


def target_in_topk(scores, labels, k):
    return scores.topk(k, dim=-1).indices.eq(labels.unsqueeze(-1)).any(dim=-1)


def local_region_losses(tuned_probs, reference_probs, efficacy_margin):
    uniform_probs = tuned_probs.new_full(
        (1, tuned_probs.size(-1)), 1 / tuned_probs.size(-1),
        dtype=torch.get_default_dtype(),
    )
    # Preserve the implementation's L1 scale (2 × TV).
    uniform_l1 = (uniform_probs - tuned_probs).abs().sum(dim=-1)
    reference_l1 = (reference_probs - tuned_probs).abs().sum(dim=-1)

    # Local Dynamic Uncertainty u stays differentiable.
    ldu = torch.stack((uniform_l1, reference_l1), dim=-1).softmax(dim=-1)[:, 0]
    ldu_column = ldu.unsqueeze(-1)
    regularized_labels = uniform_probs * (1.0 - ldu_column) + ldu_column * reference_probs
    loss_local_ood = -(regularized_labels * (tuned_probs + 1e-6).log()).sum(dim=-1).mean()

    # Batch estimate of EFF, with β = −efficacy_margin.
    centered_ldu = ldu - ldu.mean()
    reference_l1_mean = reference_l1.mean()
    dof = ldu.numel() - 1
    reference_cov = (centered_ldu * (reference_l1 - reference_l1_mean)).sum() / dof
    uniform_cov = (centered_ldu * (uniform_l1 - uniform_l1.mean())).sum() / dof
    efficacy_score = reference_cov - uniform_cov + reference_l1_mean - efficacy_margin
    loss_aux = efficacy_score.relu()
    return loss_local_ood, loss_aux


def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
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

        # EOT is the highest token ID.
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x


class PromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        prompt_cfg = cfg.TRAINER.DRLA
        n_ctx = prompt_cfg.N_CTX
        ctx_init = prompt_cfg.CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init:
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init

        else:
            if prompt_cfg.CSC:
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens
        self.class_token_position = prompt_cfg.CLASS_TOKEN_POSITION

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        position = self.class_token_position
        if position == "end":
            return torch.cat((prefix, ctx, suffix), dim=1)
        if position not in ("front", "middle"):
            raise ValueError(f"Unknown class token position: {position}")

        split = self.n_ctx // 2 if position == "middle" else 0
        prompts = []
        for i, name_len in enumerate(self.name_lens):
            row = slice(i, i + 1)
            prompts.append(torch.cat((
                prefix[row], ctx[row, :split], suffix[row, :name_len],
                ctx[row, split:], suffix[row, name_len:],
            ), dim=1))
        return torch.cat(prompts, dim=0)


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
class DrLa(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.DRLA.PREC in ("fp16", "fp32", "amp")

    def build_model(self):
        cfg = self.cfg
        self.method_cfg = cfg.TRAINER.DRLA
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        if self.method_cfg.PREC in ("fp32", "amp"):
            clip_model.float()

        self.model = CustomCLIP(cfg, classnames, clip_model)
        self.reference_text_features = self.encode_reference_prompts(
            classnames, clip_model.to(self.device)
        )
        self.reference_clip = load_clip_to_cpu(cfg).to(self.device)
        if self.method_cfg.PREC in ("fp32", "amp"):
            self.reference_clip.float()

        prompt_learner = self.model.prompt_learner
        self.model.requires_grad_(False)
        prompt_learner.requires_grad_(True)
        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(prompt_learner, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        self.optim = build_optimizer(prompt_learner, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("prompt_learner", prompt_learner, self.optim, self.sched)

        if self.device.type == "cuda" and torch.cuda.device_count() > 1:
            self.model = nn.DataParallel(self.model)

    @torch.no_grad()
    def encode_reference_prompts(self, classnames, clip_model):
        features = [
            clip_model.encode_text(clip.tokenize(f"a photo of a {name}.").to(self.device))
            for name in classnames
        ]
        features = torch.cat(features, dim=0)
        return features / features.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def reference_region_probs(self, images):
        _, region_features = self.reference_clip.encode_image(images)
        region_features = region_features / region_features.norm(dim=-1, keepdim=True)
        logit_scale = self.reference_clip.logit_scale.exp()
        logits = logit_scale * region_features @ self.reference_text_features.T
        return logits.flatten(0, 1).softmax(dim=-1)

    def forward_backward(self, batch):
        images, labels = self.parse_batch_train(batch)
        global_logits, region_logits = self.model(images)
        reference_probs = self.reference_region_probs(images)

        one_hot = F.one_hot(labels, num_classes=self.num_classes)
        loss_id = -(one_hot * global_logits.log_softmax(dim=-1)).sum(dim=-1).mean()

        region_labels = labels.repeat_interleave(region_logits.size(1))
        tuned_probs = region_logits.flatten(0, 1).softmax(dim=-1)
        # Local OOD regions rank the image label in the bottom K.
        local_ood_mask = target_in_topk(-tuned_probs, region_labels, self.method_cfg.OOD_BOTTOM_K)
        loss_local_ood, loss_aux = local_region_losses(
            tuned_probs[local_ood_mask],
            reference_probs[local_ood_mask],
            self.method_cfg.EFFICACY_MARGIN,
        )
        loss = (
            loss_id
            + self.method_cfg.LOCAL_OOD_LOSS_WEIGHT * loss_local_ood
            + self.method_cfg.GEB_AUX_LOSS_WEIGHT * loss_aux
        )
        self.model_backward_and_update(loss)

        if self.batch_idx + 1 == self.num_batches:
            self.update_lr()

        return {
            "loss": loss.item(),
            "loss_id": loss_id.item(),
            "loss_local_ood": loss_local_ood.item(),
            "loss_aux": loss_aux.item(),
            "acc": compute_accuracy(global_logits.softmax(dim=-1), labels)[0].item(),
        }

    def parse_batch_train(self, batch):
        return batch["img"].to(self.device), batch["label"].to(self.device)

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()

        model_file = "model-best.pth.tar" if epoch is None else f"model.pth.tar-{epoch}"

        for name in names:
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            # Rebuild fixed tokens for the current classes.
            state_dict.pop("token_prefix", None)
            state_dict.pop("token_suffix", None)
            print(f'Loading weights to {name} from "{model_path}" (epoch = {checkpoint["epoch"]})')
            self._models[name].load_state_dict(state_dict, strict=False)

    @torch.no_grad()
    def test(self, split=None):
        self.set_model_mode("eval")
        self.evaluator.reset()

        if split is None:
            split = self.cfg.TEST.SPLIT

        if split == "val" and self.val_loader is not None:
            data_loader = self.val_loader
        else:
            split = "test"
            data_loader = self.test_loader

        print(f"Evaluate on the *{split}* set")

        for batch in tqdm(data_loader):
            images, labels = self.parse_batch_test(batch)
            global_logits, _ = self.model_inference(images)
            self.evaluator.process(global_logits, labels)

        results = self.evaluator.evaluate()

        for k, v in results.items():
            tag = f"{split}/{k}"
            self.write_scalar(tag, v, self.epoch)

        return list(results.values())[0]

    @torch.no_grad()
    def test_ood(self, data_loader, temperature):
        self.set_model_mode("eval")
        self.evaluator.reset()

        mcm_scores, glmcm_scores = [], []
        for images, *_ in tqdm(data_loader):
            global_logits, region_logits = self.model_inference(images.to(self.device))
            global_probs = (global_logits / 100.0 / temperature).softmax(dim=-1).cpu().numpy()
            region_probs = (region_logits / 100.0 / temperature).softmax(dim=-1).cpu().numpy()
            mcm = -global_probs.max(axis=1)
            mcm_scores.append(mcm)
            glmcm_scores.append(mcm - region_probs.max(axis=(1, 2)))

        num_images = len(data_loader.dataset)
        return tuple(np.concatenate(scores)[:num_images].copy() for scores in (mcm_scores, glmcm_scores))

    @torch.no_grad()
    def test_visualize(self, img_path, label):
        self.set_model_mode("eval")
        self.evaluator.reset()

        _, preprocess = clip.load("ViT-B/16", device=self.device)
        with Image.open(img_path) as image:
            images = preprocess(image).unsqueeze(0).to(self.device)
        _, region_logits = self.model_inference(images)
        region_probs = region_logits[0].softmax(dim=-1)
        return target_in_topk(
            region_probs, torch.as_tensor(label, device=self.device), self.method_cfg.ID_TOP_K
        )
