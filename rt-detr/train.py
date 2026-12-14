import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import build
from training_common import train


if __name__ == "__main__":
    train("rt-detr", build)
