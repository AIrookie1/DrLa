import os
from pathlib import Path
import torch
from torchvision import datasets
import torchvision.transforms as transforms
import clip_w_local


_OOD_PATHS = {
    "iNaturalist": ("iNaturalist", "images_largescale/inaturalist/images"),
    "SUN": ("SUN", "images_largescale/sun/images"),
    "places365": ("Places", "images_largescale/places/images"),
    "Texture": ("Texture/images", "images_classic/texture"),
}


class _OODImageFolder(datasets.ImageFolder):
    def find_classes(self, directory):
        # OOD scores do not use class labels.
        return ["."], {".": 0}


def set_model_clip(args):
    model, _ = clip_w_local.load(args.CLIP_ckpt)

    model = model.cuda()
    normalize = transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                                         std=(0.26862954, 0.26130258, 0.27577711))  # for CLIP
    val_preprocess = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize
        ])
    return model, val_preprocess


def set_val_loader(args, preprocess=None):
    if preprocess is None:
        normalize = transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                                         std=(0.26862954, 0.26130258, 0.27577711))  # for CLIP
        preprocess = transforms.Compose([
            transforms.ToTensor(),
            normalize
        ])
    kwargs = {'num_workers': 4, 'pin_memory': True}
    if args.in_dataset == "imagenet":
        val_loader = torch.utils.data.DataLoader(
            datasets.ImageFolder(os.path.join(args.root, 'imagenet/images/val'), transform=preprocess),
            batch_size=args.batch_size, shuffle=False, **kwargs)
    else:
        raise NotImplementedError
    return val_loader


def set_ood_loader_ImageNet(args, out_dataset, preprocess=None):
    if preprocess is None:
        normalize = transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                                         std=(0.26862954, 0.26130258, 0.27577711))  # for CLIP
        preprocess = transforms.Compose([
            transforms.ToTensor(),
            normalize
        ])

    root = Path(getattr(args, "ood_root", None) or args.root).expanduser()
    legacy_path, benchmark_path = (root / subdir for subdir in _OOD_PATHS[out_dataset])
    for path in (legacy_path, benchmark_path):
        if not path.is_dir():
            continue
        try:
            dataset = _OODImageFolder(path, transform=preprocess)
        except FileNotFoundError:
            continue
        print(f"Loaded {out_dataset}: {len(dataset):,} images from {path}")
        return torch.utils.data.DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False, num_workers=4
        )

    raise FileNotFoundError(
        f"No {out_dataset} images found in {legacy_path} or {benchmark_path}. "
        "Use --ood-root to point to the OOD dataset root."
    )
