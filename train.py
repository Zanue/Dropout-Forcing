import argparse
import os


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--logdir", type=str, default="", help="Path to the directory to save logs")
    parser.add_argument("--wandb-save-dir", type=str, default="", help="Path to the directory to save wandb logs")
    parser.add_argument("--disable-wandb", action="store_true")
    parser.add_argument("--max_steps", type=int,
                        help="Stop distillation after this many critic updates and save the last checkpoint")
    parser.add_argument("--train_dropout_rate", type=float,
                        help="Dropout Forcing training rate in [0, 1). Use 0 for a full-history control.")
    args = parser.parse_args(argv)
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max_steps must be a positive integer")
    if args.train_dropout_rate is not None and not 0 <= args.train_dropout_rate < 1:
        parser.error("--train_dropout_rate must be in [0, 1)")
    return args


def main():
    args = parse_args()
    from omegaconf import OmegaConf

    config = OmegaConf.load(args.config_path)
    config.no_save = args.no_save
    if args.max_steps is not None:
        config.max_steps = args.max_steps
    if args.train_dropout_rate is not None:
        config.train_dropout_rate = args.train_dropout_rate

    # get the filename of config_path
    config_name = os.path.basename(args.config_path).split(".")[0]
    config.config_name = config_name
    config.logdir = args.logdir
    config.wandb_save_dir = args.wandb_save_dir
    config.disable_wandb = args.disable_wandb

    from trainer import ScoreDistillationTrainer
    ScoreDistillationTrainer(config).train()

    if not config.disable_wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
