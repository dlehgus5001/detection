#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${TMPDIR:-/tmp}/detection-uv-cache}"

usage() {
  echo "Usage: bash setup.sh [--download WHEELHOUSE] [all|yolox|detr|rt-detr|d-fine]" >&2
  exit 2
}

download_dir=
if [ "${1:-}" = --download ]; then
  [ -n "${2:-}" ] || usage
  download_dir=$2
  shift 2
fi
[ "$#" -le 1 ] || usage
model=${1:-all}
case "$model" in
  all)
    requirements=(-r yolox/requirements.txt -r detr/requirements.txt -r rt-detr/requirements.txt -r d-fine/requirements.txt)
    ;;
  yolox|detr|rt-detr|d-fine)
    requirements=(-r "$model/requirements.txt")
    ;;
  *)
    usage
    ;;
esac

index=${DETECTION_PACKAGE_INDEX:-https://pypi.org/simple}
if [ -n "$download_dir" ] || [ -z "${DETECTION_WHEELHOUSE:-}" ]; then
  torch_wheel='https://download-r2.pytorch.org/whl/cu129/torch-2.8.0%2Bcu129-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=02c7258e917f3043c978b53acf6f02b818db0d0d85db0e58ae578af333b9b4e2'
  vision_wheel='https://download-r2.pytorch.org/whl/cu129/torchvision-0.23.0%2Bcu129-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=6226be1b8399ef655a11965ea4975250f7823fc9b200b35deb9eeac350c667a9'
  wheels=("torch @ $torch_wheel")
  if [ "$model" != yolox ]; then
    wheels+=("torchvision @ $vision_wheel")
  fi
fi

if [ -n "$download_dir" ]; then
  python3.12 -m pip download --no-cache-dir --only-binary=:all: \
    --dest "$download_dir" --index-url "$index" "${wheels[@]}" "${requirements[@]}"
  exit
fi

if [ -n "${DETECTION_WHEELHOUSE:-}" ] && [ ! -d "$DETECTION_WHEELHOUSE" ]; then
  echo "Wheelhouse directory not found: $DETECTION_WHEELHOUSE" >&2
  exit 1
fi
if [ ! -x .venv/bin/python ]; then
  uv venv --no-python-downloads --python python3.12 .venv
fi
.venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
if [ -n "${DETECTION_WHEELHOUSE:-}" ]; then
  uv pip install --python .venv/bin/python --offline --no-index --find-links "$DETECTION_WHEELHOUSE" "${requirements[@]}"
else
  uv pip install --python .venv/bin/python --default-index "$index" "${wheels[@]}" \
    "${requirements[@]}"
fi
uv pip check --python .venv/bin/python
