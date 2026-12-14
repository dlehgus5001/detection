"""Install training add-ons from a local wheelhouse without changing the runtime."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from importlib.metadata import distributions
from pathlib import Path
from urllib.parse import unquote, urlsplit


REQUIRED_RUNTIME = {"torch", "torchvision", "numpy"}


def canonical_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def is_runtime(name):
    return name in REQUIRED_RUNTIME | {"torchaudio", "triton"} or name.startswith(("nvidia-", "cuda-"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheelhouse", required=True, type=Path, help="Local directory containing training wheels")
    parser.add_argument(
        "--requirements", type=Path, default=Path(__file__).with_name("requirements-train.txt"),
        help="Model requirements-train.txt (defaults to D-FINE)",
    )
    args = parser.parse_args()
    wheelhouse = args.wheelhouse.resolve()
    if not wheelhouse.is_dir():
        parser.error(f"Wheelhouse directory not found: {wheelhouse}")

    runtime = {}
    for package in distributions():
        name = canonical_name(package.metadata.get("Name", ""))
        if is_runtime(name):
            runtime.setdefault(name, package.version)
    missing = REQUIRED_RUNTIME - runtime.keys()
    if missing:
        parser.error(f"Activate the existing runtime first. Missing: {', '.join(sorted(missing))}")

    requirements = args.requirements.resolve()
    if not requirements.is_file():
        parser.error(f"Requirements file not found: {requirements}")
    pip = [
        sys.executable, "-m", "pip", "--disable-pip-version-check", "install",
        "--no-index", "--no-cache-dir", "--only-binary=:all:", "--find-links", str(wheelhouse),
    ]
    environment = {key: value for key, value in os.environ.items() if not key.startswith("PIP_")}
    environment["PIP_CONFIG_FILE"] = os.devnull

    try:
        with tempfile.TemporaryDirectory(prefix="detection-pip-") as temporary:
            constraints = Path(temporary) / "runtime.txt"
            constraints.write_text(
                "".join(f"{name}=={version}\n" for name, version in sorted(runtime.items())),
                encoding="utf-8",
            )
            report = Path(temporary) / "plan.json"
            subprocess.run(
                [*pip, "--dry-run", "--report", str(report), "-c", str(constraints), "-r", str(requirements)],
                env=environment, check=True,
            )
            wheels = []
            for package in json.loads(report.read_text(encoding="utf-8"))["install"]:
                name = canonical_name(package["metadata"]["name"])
                if is_runtime(name):
                    parser.error(f"Installation would change the existing runtime: {name}")
                url = urlsplit(package["download_info"]["url"])
                path = Path(unquote(url.path))
                if url.scheme != "file" or url.netloc not in ("", "localhost") or path.suffix != ".whl":
                    parser.error(f"Expected a local wheel for {name}")
                wheels.append(str(path))

            if wheels:
                subprocess.run([*pip, "--no-deps", *wheels], env=environment, check=True)
            else:
                print(f"Training dependencies from {requirements} are already installed.")
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from None


if __name__ == "__main__":
    main()
