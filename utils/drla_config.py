import argparse

import torch
from yacs.config import CfgNode

from dassl.config import get_cfg_default
from dassl.utils import collect_env_info, set_random_seed, setup_logger


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="", help="dataset root")
    parser.add_argument("--output-dir", default="", help="output directory")
    parser.add_argument("--resume", default="", help="checkpoint directory to resume")
    parser.add_argument("--seed", type=int, default=-1, help="random seed (-1 disables it)")
    parser.add_argument("--config-file", default="", help="method config file")
    parser.add_argument("--dataset-config-file", default="", help="dataset config file")
    parser.add_argument("--trainer", default="", help="trainer name (default: DrLa)")
    parser.add_argument("--backbone", default="", help="backbone name")
    parser.add_argument("--head", default="", help="head name")
    parser.add_argument("--model-dir", default="", help="checkpoint directory for evaluation")
    parser.add_argument("--load-epoch", type=int, help="checkpoint epoch for evaluation")
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="config overrides")
    return parser


def setup_cfg(args):
    cfg = get_cfg_default()
    cfg.TRAINER.NAME = "DrLa"
    cfg.TRAINER.DRLA = CfgNode({
        "N_CTX": 16,
        "CSC": False,
        "CTX_INIT": "",
        "PREC": "fp16",
        "CLASS_TOKEN_POSITION": "end",
        "OOD_BOTTOM_K": 800,
        "ID_TOP_K": 200,
        "LOCAL_OOD_LOSS_WEIGHT": 0.4,
        "GEB_AUX_LOSS_WEIGHT": 0.05,
        "EFFICACY_MARGIN": 0.7,
    })
    cfg.DATASET.SUBSAMPLE_CLASSES = "all"

    for path in (args.dataset_config_file, args.config_file):
        if path:
            cfg.merge_from_file(path)

    if args.root:
        cfg.DATASET.ROOT = args.root
    if args.output_dir:
        cfg.OUTPUT_DIR = args.output_dir
    if args.resume:
        cfg.RESUME = args.resume
    if args.seed:
        cfg.SEED = args.seed
    if args.trainer:
        cfg.TRAINER.NAME = args.trainer
    if args.backbone:
        cfg.MODEL.BACKBONE.NAME = args.backbone
    if args.head:
        cfg.MODEL.HEAD.NAME = args.head

    cfg.merge_from_list(args.opts)
    cfg.freeze()
    return cfg


def setup_runtime(args, cfg):
    if cfg.SEED >= 0:
        print(f"Setting fixed seed: {cfg.SEED}")
        set_random_seed(cfg.SEED)
    setup_logger(cfg.OUTPUT_DIR)

    if torch.cuda.is_available() and cfg.USE_CUDA:
        torch.backends.cudnn.benchmark = True

    print("** Arguments **")
    for key, value in sorted(vars(args).items()):
        print(f"{key}: {value}")
    print(f"** Config **\n{cfg}")
    print(f"** System info **\n{collect_env_info()}\n")
