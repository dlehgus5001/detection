# 객체 검출 모델 실행

Linux x86-64, Python 3.12, PyTorch 2.8.0, CUDA 12.9 기준입니다. 각 모델 폴더에 `train.py`, `infer.py`, `requirements-train.txt`, `requirements.txt`가 있습니다.

## 설치

### 기존 Python 환경 사용

Python 3.12와 PyTorch `2.8.0+cu129`를 준비한 환경을 활성화한 뒤 저장소 루트에서 버전을 확인합니다.

```bash
python -c 'import sys, torch; print(sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

루트의 `requirements.txt`는 전체 모델의 추론 requirements를 불러옵니다. 한 모델만 사용하는 경우 해당 모델의 `requirements.txt`를 지정합니다. 같은 버전의 PyTorch와 torchvision이 설치되어 있으면 pip가 기존 패키지를 사용합니다. 기존 환경에서는 활성화한 Python에 아래처럼 설치하면 됩니다.

```bash
python d-fine/install_training_deps.py --wheelhouse /mnt/wheels --requirements requirements.txt
python -m pip check
```

### 새 가상환경 설치

저장소 루트에서 `bash setup.sh`를 실행하면 `uv`로 `.venv`를 만들고 전체 모델의 의존성을 설치합니다. 한 모델만 설치하려면 `bash setup.sh detr`처럼 폴더 이름을 넘깁니다.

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

기본 추론은 각 모델 폴더의 `weights/`에 있는 파일을 사용합니다. RTMDet은 PyTorch 가중치로 실행하고, YOLOX, DETR, RT-DETR, D-FINE은 기본값으로 ONNX를 사용합니다. 각 폴더에 Apache-2.0 라이선스를 동봉했습니다.

ONNX 파일에 추론 연산 그래프와 학습된 파라미터가 들어 있습니다. `infer.py`와 `detection_common.py`는 이미지 전처리, ONNX Runtime 실행, 검출 결과 후처리를 담당합니다. DETR, RT-DETR, D-FINE을 로컬 Hugging Face 모델 폴더로 실행할 때의 PyTorch 모델 구현은 `transformers` 패키지에 있습니다. 학습한 모델은 각 폴더의 `infer.py --model /path/to/last.pth`로 바로 추론할 수 있습니다.

| 모델 | 저장소의 파일 | 출처 |
| --- | --- | --- |
| YOLOX-S | `yolox/weights/yolox_s.onnx` | [공식 ONNX 릴리스](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx) |
| DETR ResNet-50 | `detr/weights/detr.onnx` | [DETR-ONNX v1.0.0 공개 변환본](https://github.com/zhouzq-thu/DETR-ONNX/releases/tag/v1.0.0) |
| RT-DETR R18vd | `rt-detr/weights/rtdetr_r18vd_coco.onnx` | [공식 COCO PyTorch 가중치](https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth)를 ONNX로 변환 |
| D-FINE Nano | `d-fine/weights/dfine_n_coco.onnx` | [공식 COCO PyTorch 가중치](https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_n_coco.pth)를 ONNX로 변환 |
| RTMDet-S | `rtmdet/weights/rtmdet_s_coco.pth` | [공식 COCO PyTorch 가중치](https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_s_8xb32-300e_coco/rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth)의 모델 텐서와 클래스 이름을 저장 |

DETR의 `detr.onnx`, `detr.data.01`, `detr.data.02`는 같은 폴더에 보관합니다. DETR, RT-DETR, D-FINE은 `--model`로 로컬 Hugging Face 모델 폴더를 지정할 수도 있습니다. 모델 폴더에는 `config.json`, `preprocessor_config.json`, 가중치 파일을 함께 넣습니다. 분할 가중치는 인덱스와 모든 분할 파일이 필요합니다.

```bash
python yolox/infer.py --image /data/sample.jpg --device cpu
python detr/infer.py --image /data/sample.jpg --device cpu
python rt-detr/infer.py --image /data/sample.jpg --device cpu
python d-fine/infer.py --image /data/sample.jpg --device cpu
python rtmdet/infer.py --image /data/sample.jpg --device cpu
```

- `setup.sh`로 만든 환경을 사용한다면 먼저 `source .venv/bin/activate`를 실행합니다.
- 기본 `--device auto`는 사용 가능한 CUDA 장치가 있으면 GPU를 선택합니다. CPU를 지정하려면 `--device cpu`, GPU를 필수로 사용하려면 `--device cuda`를 추가합니다.
- ONNX Runtime은 프로세스에 허용된 CPU 개수를 기준으로 연산용 스레드를 최대 4개 사용합니다. `--threads 2`처럼 개수를 직접 지정할 수 있습니다. 스레드 수를 명시하면 ONNX Runtime이 스레드를 특정 CPU에 자동으로 고정하지 않습니다.
- YOLOX의 동적 입력 크기는 `--size HEIGHT WIDTH`로 지정합니다. 공식 내보내기에서 `--decode_in_inference`를 사용했으면 `--decoded`를 추가합니다. stride 64를 포함하는 모델의 raw 출력에는 `--p6`를 추가합니다.
- 출력은 JSON 배열이며, `box`는 원본 이미지의 픽셀 좌표 `[x_min, y_min, x_max, y_max]`입니다. `--threshold`로 최소 점수를 조정합니다.
- DETR ONNX의 `label_id`는 COCO 카테고리 ID입니다. 나머지 ONNX 모델은 0부터 시작하는 COCO 클래스 인덱스를 출력합니다.

## COCO 데이터셋으로 변환

`images/{train,val,test}/`와 `labels/{train,val,test}/`가 들어 있는 폴더를 지정합니다. 예를 들어 `images/train/324.jpg`의 라벨은 `labels/train/324.txt`입니다.

```bash
python convert_yolo_to_coco.py --input /data/my-yolo --output /data/COCO
```

Pillow가 설치된 환경에서 실행합니다. 클래스 번호 뒤에 정규화된 꼭짓점 쌍이 있으면 꼭짓점을 감싸는 박스로 변환합니다. 표준 YOLO 박스 행 `class cx cy width height`도 읽습니다. 결과는 `train2017/`, `val2017/`, `test2017/`와 `annotations/instances_{train,val,test}2017.json`입니다. 이미지는 새 출력 폴더에 복사됩니다.

같은 원본 사진을 학습에 사용하려면 `--link-images`를 추가합니다. 이 모드에서는 분할별 사진 폴더를 가리키는 심볼릭 링크 세 개와 COCO 라벨 JSON을 생성합니다. 학습 환경에서 원본 사진 경로를 계속 읽을 수 있어야 합니다.

```bash
python convert_yolo_to_coco.py --input /data/my-yolo --output /data/COCO-linked --link-images
```

기본 클래스 이름은 원본 YOLO ID를 사용한 `class_0` 형식입니다. COCO 카테고리 ID는 모든 분할에 걸쳐 0부터 연속으로 부여합니다. 원래 클래스 순서와 이름을 지정하려면 `--class-names /data/classes.txt`를 추가합니다. 파일의 첫 줄이 ID 0입니다. 빈 라벨과 라벨 파일이 없는 이미지는 배경 샘플로 처리하며, 누락 파일 수는 분할별로 출력합니다.

## 모델 학습

기존 Python 3.12·PyTorch 2.8·CUDA 12.9 환경을 활성화한 뒤 저장소 루트에서 실행합니다. `/mnt/training-wheels`에는 학습 requirements와 그 간접 의존성의 로컬 wheel을 준비합니다. 설치기는 현재 설치된 Torch, torchvision, NumPy 및 CUDA 패키지 버전을 고정하고 필요한 추가 wheel만 설치합니다. 이미 추가 패키지가 설치되어 있으면 이 단계는 건너뜁니다.

```bash
for model in d-fine rt-detr yolox detr rtmdet; do
  python d-fine/install_training_deps.py --wheelhouse /mnt/training-wheels \
    --requirements "$model/requirements-train.txt" || break
done
```

NumPy 1.26 환경에서는 NumPy 1.26과 호환되는 OpenCV wheel을 사용합니다. Linux x86-64·Python 3.12 환경에서 `opencv-python-headless==4.11.0.86`으로 설치와 YOLOX 학습을 확인했습니다.

공통으로 읽는 [`configs/training.toml`](configs/training.toml)에 **72 epoch, 배치 32, AdamW, 학습률 0.0002, weight decay 0.05, 입력 512×512**와 모델별 ImageNet 백본 경로가 들어 있습니다. 경로는 저장소 루트 기준 상대 경로나 절대 경로로 지정합니다. 학습은 로컬 가중치를 읽습니다.

별도 실험 설정은 원하는 항목만 TOML 파일에 적고 `--config /path/to/experiment.toml`로 선택합니다. 예를 들어 배치 크기만 조정하려면 아래처럼 작성합니다.

```toml
[training]
batch_size = 8
```

새 학습에서 CLI에 `--batch-size 4`를 명시하면 파일의 배치 크기보다 우선합니다. `--config`를 생략하면 공통 설정으로 기존 명령을 그대로 실행할 수 있습니다.

| 모델 | 기본 학습 가중치 | 소스 |
| --- | --- | --- |
| D-FINE Nano | `d-fine/weights/PPHGNetV2_B0_stage1.pth` | [D-FINE 모델 코드](https://github.com/Peterande/D-FINE/tree/c09540b2475cc6eff45b1e1322bbb28eea19bb26), [공식 HGNetV2 B0 stage 1](https://github.com/Peterande/storage/releases/download/dfinev1.0/PPHGNetV2_B0_stage1.pth), [ImageNet SSLD 사전학습](https://github.com/PaddlePaddle/PaddleClas/blob/develop/docs/zh_CN/models/ImageNet1k/PP-HGNetV2.md) |
| RT-DETR R18vd | `rt-detr/weights/resnet18vd-imagenet.pth` | [RT-DETR 모델 코드](https://github.com/lyuwenyu/RT-DETR/tree/0e359ab8821311d31108c3956111bf261a556056/rtdetr_pytorch), [PaddleResNet18-vd](https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet18_vd_pretrained_from_paddle.pth) |
| YOLOX | `weights/resnet50-imagenet.pth` | [YOLOX PAFPN, 디코딩 및 학습 손실](https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee), [torchvision ImageNet-1K ResNet50 V1](https://download.pytorch.org/models/resnet50-0676ba61.pth) |
| DETR ResNet-50 | `weights/resnet50-imagenet.pth` | [Transformers DETR](https://huggingface.co/docs/transformers/v4.57.3/model_doc/detr), [torchvision ImageNet-1K ResNet50 V1](https://download.pytorch.org/models/resnet50-0676ba61.pth) |
| RTMDet-S | `rtmdet/weights/cspnext-s_imagenet_600e-ea671761.pth` | [공식 CSPNeXt-S ImageNet 체크포인트](https://download.openmmlab.com/mmdetection/v3.0/rtmdet/cspnext_rsb_pretrain/cspnext-s_imagenet_600e-ea671761.pth) |

YOLOX 기본 학습은 ImageNet ResNet-50 백본과 YOLOX-S의 PAFPN 및 검출 헤드를 사용합니다. 공식 YOLOX-S CSPDarknet으로 파인튜닝하려면 `--weights yolox/weights/yolox_s_coco.pth`를 지정합니다. RT-DETR과 D-FINE도 각 폴더에 포함된 `rtdetr_r18vd_coco.pth`와 `dfine_n_coco.pth`를 `--weights`로 지정할 수 있습니다. DETR의 `--weights`는 로컬 Hugging Face DETR 모델 폴더를 받습니다.

RTMDet-S 기본 학습은 CSPNeXt-S 백본을 ImageNet 가중치로 초기화하고 neck과 검출 헤드를 새로 학습합니다. ImageNet 파일이 없는 환경에서는 표의 공식 체크포인트를 받아 지정된 경로에 넣습니다. COCO 파인튜닝을 선택하려면 `--weights rtmdet/weights/rtmdet_s_coco.pth`를 명시합니다. 해당 옵션을 사용한 학습을 `--resume`으로 이어갈 경우에도 기존 초기화 결과를 유지합니다. 학습 의존성은 `rtmdet/requirements-train.txt`로 설치합니다.

`--data-format yolo`는 원본 `images/{train,val}/`와 `labels/{train,val}/`를 읽습니다. 정규화된 다각형 라벨은 꼭짓점을 감싸는 수평 박스로 메모리에서 계산합니다. `--clip-labels`는 `1.00072`처럼 경계를 넘는 좌표를 원본 라벨을 수정하지 않고 이미지 범위로 제한합니다. 원본 이미지를 가리키는 경로를 사용하며 변환용 데이터셋이나 COCO 라벨 JSON이 필요하지 않습니다. 이미 COCO 데이터셋이 있으면 `--data-format coco`와 `train2017/`, `val2017/`, `annotations/instances_{train,val}2017.json`이 들어 있는 루트를 사용합니다.

```bash
DATA=/home/work/org_public_datasets_gpfs/M4-SAR/sar
RUNS="$PWD/runs"

for model in d-fine rt-detr yolox detr rtmdet; do
  CUDA_VISIBLE_DEVICES=0 python "$model/train.py" --data "$DATA" --data-format yolo \
    --clip-labels --output-dir "$RUNS/$model" --device cuda --use-amp || break
done
```

한 모델만 실행하려면 `model=d-fine`처럼 폴더 이름을 설정하고 반복문의 학습 명령 하나를 실행합니다. 짧게 점검하려면 별도 출력 폴더를 지정하고 `--epochs 1 --batch-size 2`를 추가합니다. CPU 실행은 `--device cpu`를 사용합니다. 기존 학습을 이어갈 때는 `--resume "$RUNS/$model/last.pth"`와 실행할 총 epoch 수를 지정합니다. 체크포인트의 optimizer 상태와 입력 크기를 이어받습니다.

DETR은 `--use-amp`를 지정하면 BF16을 지원하는 CUDA GPU에서 BF16으로 학습하고, 그 외에는 FP32로 학습합니다. 박스 매칭과 loss 계산은 FP32로 처리합니다. 시작 로그에서 `precision=bf16` 또는 `precision=fp32`를 확인할 수 있습니다.

DETR 새 학습은 중간 디코더 보조 손실을 사용합니다. `--lr`은 백본 이외의 파라미터에 적용하며 백본에는 그 1/10을 적용합니다. 기본값 기준으로 각각 `0.0002`, `0.00002`입니다. 시작 로그에 `auxiliary_loss`와 `backbone_lr`가 표시됩니다. `--resume`은 체크포인트에 저장된 보조 손실 설정과 optimizer 그룹 및 학습률을 사용합니다.

DETR을 새로 학습할 때 `--backbone-stride 16`은 DC5를 사용하고, `--backbone-stride 8`은 더 촘촘한 특징맵을 사용합니다. 512×512 입력에서 마지막 특징맵은 stride 32, 16, 8에서 각각 16×16, 32×32, 64×64입니다. 세 설정 모두 같은 로컬 ImageNet ResNet-50 가중치로 초기화합니다. Stride 8은 인코더에 4,096개 토큰이 들어가므로 먼저 `--batch-size 1`로 GPU 메모리 사용량을 확인합니다. 스트라이드를 비교할 때는 각각 새 출력 폴더에서 시작하고 배치 크기와 `--use-amp` 사용 여부를 맞춥니다. `--resume`과 학습 체크포인트 추론은 저장된 스트라이드를 사용합니다.

D-FINE Nano를 새로 학습할 때 `--min-feature-stride 8`을 추가하면 기본 stride 16·32에 stride 8 특징맵을 함께 사용합니다. 512×512 입력에서 stride 8 특징맵은 64×64입니다. 기본 모델과 같은 로컬 ImageNet HGNetV2-B0 가중치로 초기화하며, `--min-feature-stride 16`을 지정하면 기본 모델을 학습합니다. 학습 재개와 체크포인트 추론·평가는 저장된 특징맵 구성을 사용합니다.

D-FINE Nano 새 학습은 두 스트라이드 설정에서 같은 공식 파라미터 그룹을 사용합니다. 기본 `--lr 0.0002`에서 백본 학습률은 `0.0001`이며, weight decay 예외 그룹에는 `0`, 나머지에는 `--weight-decay` 값을 적용합니다. 처음 500 스텝은 선형 워밍업을 사용합니다. `--resume`은 체크포인트의 optimizer와 워밍업 상태를 이어받습니다.

YOLOX, RT-DETR, DETR, RTMDet은 데이터 읽기와 모델 초기화를 먼저 출력합니다. 각 epoch의 첫 배치, 10배치마다, 마지막 배치에서 진행률과 loss를 표시하고 검증 시작 시점을 출력합니다.

### 학습한 가중치로 추론

각 폴더의 `last.pth`를 해당 모델의 `infer.py`에 지정합니다. 출력 JSON의 `box`는 원본 영상의 픽셀 좌표 `[xmin, ymin, xmax, ymax]`입니다. `label_id`는 모델 내부 연속 인덱스이며 `label`은 원본 클래스에 대응하는 이름입니다. 예를 들어 YOLO ID 2의 이름은 `class_2`입니다.

```bash
IMAGE=/path/to/test/image.jpg
for model in d-fine rt-detr yolox detr rtmdet; do
  CUDA_VISIBLE_DEVICES=0 python "$model/infer.py" --model "$RUNS/$model/last.pth" \
    --image "$IMAGE" --device cuda --threshold 0.3 || break
done
```

### 모델별 검증 이미지에 박스 표시 및 정답 비교

YOLOX, RTMDet, RT-DETR, D-FINE, DETR은 각 모델 폴더의 `evaluate.py`로 평가합니다. 학습한 `last.pth`를 사용해 `images/val/` 전체를 추론하고 같은 이름의 `labels/val/*.txt`와 비교합니다.

```bash
for model in yolox rtmdet rt-detr d-fine detr; do
  python "$model/evaluate.py" --model "runs/$model/last.pth" --data "$DATA" \
    --split val --clip-labels --output-dir "predictions/${model}-val" --device cuda || break
done
```

- `images/ground_truth/`에는 원본 이미지 크기로 환산한 정답 박스와 클래스를 그린 JPG를 저장합니다. 작은 박스 바깥의 원은 위치를 찾기 위한 표시이며, 평가에는 사각형의 좌표를 사용합니다.
- `images/predictions/`에는 예측 박스와 클래스, confidence를 그린 JPG를 저장합니다. 맞힌 검출은 초록색, 오검출은 빨간색입니다. 각 이미지의 두 JPG는 같은 파일명을 사용합니다.
- `results.jsonl`에는 이미지별 박스, confidence 원값(`score`), 매칭 결과와 두 JPG 경로를 기록합니다. `summary.json`에는 전체 TP·FP·FN, precision, recall, F1을 기록합니다.
- 기본 점수 임계값은 `--threshold 0.3`, IoU 임계값은 `--iou-threshold 0.5`입니다. 점수가 높은 예측부터 같은 클래스의 정답과 1대1로 매칭합니다.
- 기존 학습과 동일하게 라벨 파일이 빠진 이미지는 배경으로 집계하며, 누락 파일 수를 `missing_label_files`에 기록합니다.

`--split test`를 지정하면 `images/test/`와 `labels/test/`를 평가합니다.
