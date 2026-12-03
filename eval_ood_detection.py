import numpy as np

import clip_w_local
import datasets.imagenet
import trainers.drla
from dassl.engine import build_trainer
from utils.detection_util import get_and_print_results
from utils.drla_config import make_parser, setup_cfg, setup_runtime
from utils.plot_util import plot_distribution
from utils.train_eval_util import set_ood_loader_ImageNet, set_val_loader


def main(args):
    cfg = setup_cfg(args)
    args.root = cfg.DATASET.ROOT
    _, preprocess = clip_w_local.load(cfg.MODEL.BACKBONE.NAME)
    setup_runtime(args, cfg)

    out_datasets = ("iNaturalist", "SUN", "places365", "Texture")
    ood_loaders = {
        name: set_ood_loader_ImageNet(args, name, preprocess) for name in out_datasets
    }
    id_data_loader = set_val_loader(args, preprocess)

    trainer = build_trainer(cfg)

    trainer.load_model(args.model_dir, epoch=args.load_epoch)

    in_score_mcm, in_score_gl = trainer.test_ood(id_data_loader, args.T)

    auroc_list_mcm, aupr_list_mcm, fpr_list_mcm = [], [], []
    auroc_list_gl, aupr_list_gl, fpr_list_gl = [], [], []

    for out_dataset, ood_loader in ood_loaders.items():
        print(f"Evaluating OOD dataset {out_dataset}")
        out_score_mcm, out_score_gl = trainer.test_ood(ood_loader, args.T)

        print("MCM score")
        get_and_print_results(args, in_score_mcm, out_score_mcm,
                              auroc_list_mcm, aupr_list_mcm, fpr_list_mcm)

        print("GL-MCM score")
        get_and_print_results(args, in_score_gl, out_score_gl,
                              auroc_list_gl, aupr_list_gl, fpr_list_gl)

        plot_distribution(args, in_score_mcm, out_score_mcm, out_dataset, score='MCM')
        plot_distribution(args, in_score_gl, out_score_gl, out_dataset, score='GLMCM')

    print("MCM avg. FPR:{}, AUROC:{}, AUPR:{}".format(np.mean(fpr_list_mcm), np.mean(auroc_list_mcm), np.mean(aupr_list_mcm)))
    print("GL-MCM avg. FPR:{}, AUROC:{}, AUPR:{}".format(np.mean(fpr_list_gl), np.mean(auroc_list_gl), np.mean(aupr_list_gl)))


if __name__ == "__main__":
    parser = make_parser()
    parser.add_argument("--in_dataset", choices=["imagenet"], default="imagenet")
    parser.add_argument("--ood-root", help="OOD dataset root (defaults to the ImageNet root)")
    parser.add_argument("-b", "--batch-size", type=int, default=512)
    parser.add_argument("--temperature", "--T", dest="T", type=float, default=1.0)
    main(parser.parse_args())
