from dassl.engine import build_trainer

import datasets.imagenet
import trainers.drla
from utils.drla_config import make_parser, setup_cfg, setup_runtime


def main(args):
    cfg = setup_cfg(args)
    setup_runtime(args, cfg)
    trainer = build_trainer(cfg)

    if args.eval_only:
        trainer.load_model(args.model_dir, epoch=args.load_epoch)
        trainer.test()
    elif not args.no_train:
        trainer.train()


if __name__ == "__main__":
    parser = make_parser()
    parser.add_argument("--eval-only", action="store_true", help="evaluate without training")
    parser.add_argument("--no-train", action="store_true", help="build without training")
    main(parser.parse_args())
