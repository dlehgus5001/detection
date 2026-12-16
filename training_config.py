"""Read the training settings shared by the four detector launchers."""

import math
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs/training.toml"


def load_settings(override_path):
    with DEFAULT_CONFIG.open("rb") as handle:
        settings = tomllib.load(handle)
    if override_path is not None:
        with override_path.open("rb") as handle:
            overrides = tomllib.load(handle)
        for section, entries in overrides.items():
            if section not in settings or not isinstance(entries, dict):
                raise ValueError(f"Invalid section {section!r} in {override_path}")
            unknown = entries.keys() - settings[section].keys()
            if unknown:
                raise ValueError(f"Unknown keys in [{section}]: {', '.join(sorted(unknown))}")
            settings[section].update(entries)
    return settings


def parse_training_args(parser, architecture, *, min_size):
    parser.add_argument("--config", type=Path, help="TOML overrides for the settings in configs/training.toml")
    parser.add_argument("--epochs", type=int, help="Total epochs, including resumed epochs")
    parser.add_argument("--batch-size", type=int, help="Training and validation batch size")
    parser.add_argument("--size", type=int, help="Square input size (resumed runs use the checkpoint size)")
    parser.add_argument("--lr", type=float, help="Initial learning rate")
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--workers", type=int, help="Data loader workers per split")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    try:
        settings = load_settings(args.config)
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot read training config: {exc}")

    optimizer = settings["optimizer"]
    defaults = settings["training"] | {"lr": optimizer["lr"], "weight_decay": optimizer["weight_decay"]}
    if args.resume is not None:
        # The checkpoint supplies the default size when resuming.
        defaults.pop("size")
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)

    for name in ("epochs", "batch_size", "workers", "seed"):
        if type(getattr(args, name)) is not int:
            parser.error(f"{name} must be an integer")
    if args.batch_size < 1 or args.epochs < 1 or args.workers < 0:
        parser.error("--batch-size and --epochs must be positive and --workers must be nonnegative")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if args.size is not None and (type(args.size) is not int or args.size < min_size or args.size % 32):
        parser.error(f"--size must be a multiple of 32 and at least {min_size}")
    if args.resume is None and args.size is None:
        parser.error("Set an input size in [training] or with --size")
    for name in ("lr", "weight_decay"):
        value = getattr(args, name)
        if type(value) not in (int, float) or not math.isfinite(value):
            parser.error(f"{name} must be a finite number")
    if args.lr <= 0 or args.weight_decay < 0:
        parser.error("--lr must be positive and --weight-decay must be nonnegative")

    args.optimizer = optimizer["name"]
    if args.optimizer != "AdamW":
        parser.error("The supported optimizer is AdamW")
    args.backbone = None
    if args.resume is None and args.weights is None:
        backbones = settings["backbones"]
        section = "backbones" if architecture in backbones else "detector_weights"
        path = settings[section][architecture]
        if not isinstance(path, str) or not path:
            parser.error(f"[{section}].{architecture} must be a local checkpoint path")
        checkpoint = ROOT / path
        if not checkpoint.is_file():
            parser.error(f"Missing training initialization checkpoint: {checkpoint}")
        if section == "backbones":
            args.backbone = checkpoint
        else:
            args.weights = checkpoint
    return args
