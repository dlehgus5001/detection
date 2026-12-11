# 객체 검출 모델 실행

Linux x86-64, Python 3.12, PyTorch 2.8.0, CUDA 12.9 기준입니다. 각 모델 폴더에 이미지 한 장을 추론하는 `infer.py`와 `requirements.txt`가 있습니다.

## 설치

저장소 루트에서 `bash setup.sh`를 실행하면 `uv`로 `.venv`를 만들고 네 모델의 의존성을 설치합니다. 한 모델만 설치하려면 `bash setup.sh detr`처럼 폴더 이름을 넘깁니다.

기본 설치에는 공식 PyTorch wheel 호스트 `download-r2.pytorch.org`, PyPI 및 wheel 다운로드 호스트 `pypi.org`, `files.pythonhosted.org` 접근이 필요합니다. 의존성은 `DETECTION_PACKAGE_INDEX`로 내부 PyPI 미러를 지정할 수 있습니다.

### 폐쇄망 설치

패키지 다운로드가 허용된 Linux x86-64 머신에서 Python 3.12와 pip로 PyTorch CUDA wheel 및 전이 의존성을 한 폴더에 내려받습니다. 한 모델만 준비하려면 명령 끝에 모델 폴더 이름을 추가합니다. 전체 wheel은 수 GB입니다.

```bash
bash setup.sh --download "$PWD/wheelhouse"
```

소스, wheelhouse, 모델 파일을 허용된 경로로 폐쇄망 머신에 옮깁니다. 대상 머신에는 Python 3.12와 `uv`가 필요하며, GPU 추론에는 CUDA 12.9 빌드를 지원하는 NVIDIA 드라이버도 필요합니다. 이전에 준비한 로컬 wheelhouse가 있으면 그대로 지정할 수 있습니다.

```bash
DETECTION_WHEELHOUSE=/mnt/wheels bash setup.sh
```

이 모드는 패키지 인덱스 접속과 Python 자동 다운로드를 비활성화합니다. GitHub에 접속할 수 없는 머신에는 저장소 소스도 함께 반입합니다.

통합 반입 패키지를 풀었다면 `detection/`에서 `DETECTION_WHEELHOUSE="$PWD/wheelhouse" bash setup.sh`를 실행합니다. `uv` 설치가 필요하면 패키지에 포함된 `uv` wheel을 로컬 Python 환경에 설치한 뒤 해당 환경의 `uv`를 PATH에 추가합니다.

## 추론

네 모델 모두 각 모델 폴더의 `weights/`에 있는 ONNX를 기본값으로 사용합니다. 각 폴더에 Apache-2.0 라이선스를 동봉했습니다.

| 모델 | 저장소의 파일 | 출처 |
| --- | --- | --- |
| YOLOX-S | `yolox/weights/yolox_s.onnx` | [공식 ONNX 릴리스](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx) |
| DETR ResNet-50 | `detr/weights/detr.onnx` | [DETR-ONNX v1.0.0 공개 변환본](https://github.com/zhouzq-thu/DETR-ONNX/releases/tag/v1.0.0) |
| RT-DETR R18vd | `rt-detr/weights/rtdetr_r18vd_coco.onnx` | [공식 COCO PyTorch 가중치](https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth)를 ONNX로 변환 |
| D-FINE Nano | `d-fine/weights/dfine_n_coco.onnx` | [공식 COCO PyTorch 가중치](https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_n_coco.pth)를 ONNX로 변환 |

DETR의 `detr.onnx`, `detr.data.01`, `detr.data.02`는 같은 폴더에 보관합니다. DETR, RT-DETR, D-FINE은 `--model`로 로컬 Hugging Face 모델 폴더를 지정할 수도 있습니다. 모델 폴더에는 `config.json`, `preprocessor_config.json`, 가중치 파일을 함께 넣습니다. 분할 가중치는 인덱스와 모든 분할 파일이 필요합니다.

```bash
.venv/bin/python yolox/infer.py --image /data/sample.jpg
.venv/bin/python detr/infer.py --image /data/sample.jpg
.venv/bin/python rt-detr/infer.py --image /data/sample.jpg
.venv/bin/python d-fine/infer.py --image /data/sample.jpg
```

- 기본 `--device auto`는 사용 가능한 CUDA 장치가 있으면 GPU를 선택합니다. CPU를 지정하려면 `--device cpu`, GPU를 필수로 사용하려면 `--device cuda`를 추가합니다.
- YOLOX의 동적 입력 크기는 `--size HEIGHT WIDTH`로 지정합니다. 공식 내보내기에서 `--decode_in_inference`를 사용했으면 `--decoded`를 추가합니다. stride 64를 포함하는 모델의 raw 출력에는 `--p6`를 추가합니다.
- 출력은 JSON 배열이며, `box`는 원본 이미지의 픽셀 좌표 `[x_min, y_min, x_max, y_max]`입니다. `--threshold`로 최소 점수를 조정합니다.
- DETR ONNX의 `label_id`는 COCO 카테고리 ID입니다. 나머지 ONNX 모델은 0부터 시작하는 COCO 클래스 인덱스를 출력합니다.
