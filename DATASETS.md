# Dataset Preparation

## In-Distribution: ImageNet-1K

1. Obtain the ILSVRC 2012 training and validation images from the [official ImageNet download page](https://www.image-net.org/download.php). Follow ImageNet's access and usage terms.
2. Organize both splits into one directory per synset, under `imagenet/images/train/` and `imagenet/images/val/`. The training archive contains one tar per class; extract each into its synset directory. The validation archive is flat; use the ILSVRC 2012 development kit's validation labels and synset metadata to place each image into its class directory.
3. Download the [ImageNet class-name mapping linked by LoCoOp](https://drive.google.com/file/d/1-61f_ol79pViBFDG_IDlUQSwoLcn2XXF/view) and place it at `data/imagenet/classnames.txt`, regardless of the downloaded filename. It must contain one `<synset> <class name>` entry per line, where the synset matches the folder name.

```text
data/
`-- imagenet/
    |-- classnames.txt
    `-- images/
        |-- train/
        |   |-- n01440764/
        |   `-- ...
        `-- val/
            |-- n01440764/
            `-- ...
```

The loader writes `preprocessed.pkl` and `split_fewshot/` under `imagenet/`, so that directory must be writable. Regenerate these local caches if the dataset moves to a different path; the caches contain absolute image paths.

## Out-of-Distribution Benchmark

Use the curated archives from the [large-scale OOD benchmark](https://github.com/deeplearning-wisc/large_scale_ood#out-of-distribution-dataset), not the full original releases of iNaturalist, SUN, or Places. For Texture, use the full Describable Textures Dataset (DTD).

| Dataset | Download | Path under the OOD root | Expected images |
| --- | --- | --- | ---: |
| iNaturalist | [iNaturalist.tar.gz](https://pages.cs.wisc.edu/~huangrui/imagenet_ood_dataset/iNaturalist.tar.gz) | `iNaturalist/` | 10,000 |
| SUN | [SUN.tar.gz](https://pages.cs.wisc.edu/~huangrui/imagenet_ood_dataset/SUN.tar.gz) | `SUN/` | 10,000 |
| Places | [Places.tar.gz](https://pages.cs.wisc.edu/~huangrui/imagenet_ood_dataset/Places.tar.gz) | `Places/` | 10,000 |
| Texture | [DTD download page](https://www.robots.ox.ac.uk/~vgg/data/dtd/) | `Texture/images/` | 5,640 |

Extract each archive and arrange its images under the corresponding case-sensitive directory. For DTD, put the extracted `dtd/images/` directory at `Texture/images/`. The loader searches recursively, so class subdirectories may be retained.

If all datasets share `./data`, no extra flag is needed. To keep OOD datasets elsewhere, set `DRLA_OOD_ROOT=/path/to/ood-data` for the Bash scripts or pass `--ood-root /path/to/ood-data` to `eval_ood_detection.py`.

The loader also accepts these alternate paths relative to the OOD root: `images_largescale/inaturalist/images`, `images_largescale/sun/images`, `images_largescale/places/images`, and `images_classic/texture`. If both layouts contain images for a dataset, the path in the table takes precedence.
