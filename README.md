# 경량 ViT 기반 내시경 영상 분류 모델의 양자화 재현 (Kvasir-Capsule)

2026학년도 2학기 사물인터넷 Project 2 · 오전반 9팀(9조) · 주제: **경량화** · 수행 수준: **구동**

이 저장소는 구현체 논문의 공개 코드를 직접 실행해 논문의 모델 크기와 분류 성능을 재현하고, 그 과정에서 확인한 코드의 동작을 정리한 포트폴리오입니다. 원본 코드는 이 저장소에 복사하지 않았고, 원본 저장소를 내려받은 뒤 `scripts/`의 스크립트로 필요한 부분만 바꿔 실행합니다.

---

## 1. 주제와 선정 논문

| 구분 | 논문 | 게재지 · 연도 | 링크 |
|---|---|---|---|
| 서베이 논문 | Lightweight Deep Learning for Resource-Constrained Environments: A Survey (Liu et al.) | ACM Computing Surveys, 2024 | https://doi.org/10.1145/3657282 |
| 구현체 논문 | On-Edge Deployment of Vision Transformers for Medical Diagnostics Using the Kvasir-Capsule Dataset (Varam et al.) | Applied Sciences 14(18), 8115, 2024 | https://doi.org/10.3390/app14188115 |

- **원본 저장소:** https://github.com/DaraVaram/Lightweight-ViTs-for-Medical-Diagnostics
  (재현에 사용한 커밋: `5557cae990013a0ea93ef9ec76c8cac4ab99061a`, MIT License)
- **데이터셋:** Kvasir-Capsule labelled images — https://datasets.simula.no/kvasir-capsule/

구현체 논문은 경량 Vision Transformer 7종을 무선 캡슐 내시경 영상 분류에 학습시킨 뒤, FP16 양자화와 QAT(양자화 인지 학습)를 적용해 모델 크기와 F1-score를 비교했습니다. 이 저장소는 그중 **MobileViT-V2-050** 모델을 대상으로 재현했습니다.

## 2. 저장소 구성

```
├─ README.md                     이 문서
├─ requirements-windows.txt      원본 requirements.txt에서 Windows용으로 1줄만 바꾼 설치 목록
├─ scripts/
│  ├─ split_data.py              데이터셋을 9개 클래스 × 500장으로 뽑아 train/val/test로 분할
│  ├─ make_run_scripts.sh        원본 학습·평가 스크립트에서 경로·모델 설정만 바꾼 실행용 사본 생성
│  ├─ evaluate_all.sh            F32 · F16 · INT8 · QAT 모델 4개를 테스트 데이터로 평가
│  ├─ check_qat_layers.py        원본 QAT 코드가 양자화 층을 실제로 만드는지 확인
│  └─ diag_int8.py               INT8 모델의 입출력 양자화 설정과 예측 분포 진단
├─ results/
│  └─ RESULTS.md                 재현 결과 표 (실행 로그는 이 폴더에 함께 보관)
└─ NOTICE.md                     원본 저장소 저작권 표시
```

## 3. 실행 방법

### 3-1. 실행 환경

| 항목 | 사용한 환경 |
|---|---|
| 운영체제 | Windows 데스크탑 (명령은 Git Bash에서 실행) |
| 연산 장치 | CPU (GPU 미사용) |
| Python | 3.10 (원본이 지정한 TensorFlow 2.10은 Python 3.11 이상에서 설치되지 않음) |
| 주요 패키지 | tensorflow 2.10.0, tensorflow-model-optimization 0.8.0, kecam(keras_cv_attention_models) 1.4.1 |
| 소요 시간 | 학습 → 4개 모델 저장까지 약 50분, 평가 약 10분 |

### 3-2. 설치

```bash
# 1) 원본 저장소와 이 저장소를 내려받는다 (경로가 짧은 폴더에서 진행)
git clone https://github.com/DaraVaram/Lightweight-ViTs-for-Medical-Diagnostics iot
git clone <이 저장소 주소> portfolio

# 2) Python 3.10 가상환경을 만들고 켠다
cd iot
py -3.10 -m venv venv
source venv/Scripts/activate        # Linux/macOS: source venv/bin/activate

# 3) 패키지를 설치한다
python -m pip install -r ../portfolio/requirements-windows.txt
python -c "import tensorflow as tf; print(tf.__version__)"   # 2.10.0이 출력되면 성공
```

- Windows에서는 원본 requirements.txt의 `tensorflow-io-gcs-filesystem==0.34.0`이 Windows용 설치 파일이 없어 설치되지 않습니다. `requirements-windows.txt`는 이 줄만 `0.31.0`으로 바꾼 것입니다. Linux에서는 원본 requirements.txt를 그대로 써도 됩니다.
- 설치 중 `No such file or directory ... Windows Long Path` 오류가 나면 폴더 경로가 너무 긴 것입니다. 저장소 폴더를 `C:\Users\<이름>\Desktop\iot`처럼 짧은 경로에 두고 다시 설치합니다.
- `cudart64_110.dll not found` 경고는 GPU 라이브러리가 없다는 뜻이며, CPU로 실행되므로 무시해도 됩니다.

### 3-3. 데이터 준비

1. https://datasets.simula.no/kvasir-capsule/ 에서 labelled images를 내려받습니다. 클래스별 `.tar.gz` 파일 14개가 들어 있습니다.
2. 논문이 사용한 9개 클래스만 압축을 풉니다.

```bash
cd <labelled_images 폴더>
for c in normal_clean_mucosa ileocecal_valve reduced_mucosal_view pylorus angiectasia ulcer foreign_body lymphangiectasia erosion; do
  mkdir -p extracted/$c && tar -xzf $c.tar.gz -C extracted/$c
done
```

3. 클래스마다 500장을 뽑아 train 350 / val 75 / test 75장으로 나눕니다. 시드를 42로 고정해 같은 분할을 다시 만들 수 있습니다.

```bash
python <portfolio 폴더>/scripts/split_data.py extracted data
# 마지막 출력: train: 3150 images / val: 675 images / test: 675 images
```

### 3-4. 학습과 양자화

```bash
cd <iot 폴더>
bash ../portfolio/scripts/make_run_scripts.sh . <labelled_images 폴더>/data ./models 15
python Code/Model_Preparation_run.py 2>&1 | tee prep_log.txt
```

`Model_Preparation_run.py`는 학습(15 epoch) → F32 변환 → F16 양자화 → INT8 양자화 → QAT 재학습(15 epoch)과 변환을 차례로 실행하고, `models/` 폴더에 `.tflite` 파일 4개를 저장합니다. INT8 변환의 보정 단계는 화면 출력 없이 10~20분 걸릴 수 있습니다.

> 학습 로그의 "Checking on testing data" 보고서는 원본 코드의 버그로 의미가 없습니다(4장 참고). 테스트 성능은 다음 단계에서 따로 측정합니다.

### 3-5. 평가

```bash
bash ../portfolio/scripts/evaluate_all.sh . ./models | tee test_log.txt
python ../portfolio/scripts/check_qat_layers.py            # QAT 코드의 층 구성 확인 (학습 없음)
python ../portfolio/scripts/diag_int8.py <data>/test ./models   # INT8 모델 진단 (선택)
```

## 4. 수행 내역

### 4-1. 직접 구동

- Windows 데스크탑의 Python 3.10 환경에서 원본 코드의 학습, 4종 양자화, 평가를 끝까지 실행했습니다.
- 원본 저장소에 없는 데이터 분할 코드를 직접 작성했습니다(`split_data.py`). 9개 클래스의 원본 이미지 수(34,338 / 4,189 / 2,906 / 1,529 / 866 / 854 / 776 / 592 / 506)가 논문 Table 3과 일치하는 것을 확인했습니다.

### 4-2. 수정한 부분

학습 방법(모델 구조, 고정한 사전학습 층, 학습률 1e-4, batch 32, 15 epoch)은 바꾸지 않았습니다. 바꾼 부분은 다음과 같고, 모두 `make_run_scripts.sh`에 그대로 드러나 있습니다.

| 파일 | 바꾼 부분 | 이유 |
|---|---|---|
| Model_Preparation.py 42~44줄 | 데이터 경로 지정 (43줄의 닫히지 않은 문자열 포함) | 원본은 경로가 비어 있고 43줄 문법 오류로 실행되지 않음 |
| Model_Preparation.py 47, 97줄 | RepViT-M11(224) → MobileViT-V2-050(256) | 논문의 7개 모델 중 가장 작은 모델을 논문의 입력 크기로 재현 |
| Model_Preparation.py 169·182·207·247줄 | 모델 저장 경로와 파일 이름 | 저장 위치 지정 |
| Model_Testing.py 21·22·73줄 | 테스트 경로, 입력 크기 256, 평가할 모델 경로 | 4개 모델을 차례로 평가 |
| requirements.txt | tensorflow-io-gcs-filesystem 0.34.0 → 0.31.0 | Windows 설치 파일 부재 (학습과 무관한 패키지) |

### 4-3. 코드 검증에서 확인한 사항

1. **테스트 평가 라벨 불일치 (Model_Preparation.py 147~158줄):** 테스트 성능을 출력하는 부분이 테스트 이미지의 예측을 검증(val) 데이터의 정답과 비교합니다. 그래서 테스트 성능은 이미지와 정답을 올바르게 짝짓는 `Model_Testing.py`로 측정했습니다.
2. **QAT의 양자화 인지 학습 단계 누락 (217~245줄):** 원본 코드는 `quantize_annotate_layer`로 층에 표시만 하고 `quantize_apply`를 호출하지 않습니다. `check_qat_layers.py`로 확인한 결과, 원본 코드의 모델에는 표시 층(QuantizeAnnotate) 57개만 있고 실제 양자화 층은 0개였습니다. 같은 모델에 `quantize_apply`를 적용하면 양자화 층(QuantizeWrapperV2)이 100개 생깁니다. 따라서 원본 코드의 "QAT"는 일반 재학습 후 가중치만 8비트로 바꾸는 사후 양자화와 같습니다.
3. **INT8 완전 양자화의 성능 붕괴:** 원본 코드가 함께 만드는 INT8 모델은 논문에 보고되지 않았습니다. 재현 결과 F1이 2.94%로, 거의 모든 이미지를 한 클래스로 예측했습니다.

### 4-4. 확장

이번 수행 수준은 구동이며, 원본 코드의 학습 방법을 바꾸는 확장은 하지 않았습니다. `quantize_apply`를 추가한 실제 QAT와의 비교, 다른 모델과 반복 실험은 향후 과제로 남깁니다.

## 5. 재현 결과 요약

| 모델 | 파일 크기 (MB) | 논문 크기 | 정확도 (%) | F1 (%) | 논문 F1 (%) |
|---|---|---|---|---|---|
| F32 | 5.50 | 5.50 | 72.74 | 72.39 | 90.34 |
| F16 | 2.89 | 2.89 | 72.89 | 72.55 | 90.33 |
| INT8 | 1.83 | – | 10.67 | 2.94 | – |
| QAT | 1.70 | 1.70 | 53.78 | 52.44 | 70.02 |

- 모델 파일 크기는 논문과 같았습니다. 크기는 모델 구조와 가중치 저장 형식으로 정해지므로, 이 결과는 논문과 같은 모델과 양자화 설정을 사용했다는 확인입니다.
- F1 절대값은 논문보다 약 18%p 낮았습니다. 논문에 데이터 샘플링과 분할 방법이 공개되지 않았고 코드에 시드 고정이 없어, 같은 데이터로 실험했다고 보장할 수 없습니다.
- F32 대비 변화 폭은 논문과 같았습니다. F16은 +0.16%p(논문 −0.01%p), QAT는 −19.95%p(논문 −20.32%p)였습니다.

자세한 수치와 로그 위치는 [results/RESULTS.md](results/RESULTS.md)에 정리했습니다.

## 6. 한계

- 한 번 실행한 결과이며, 원본 코드에 시드 고정이 없어 다시 실행하면 수치가 조금 달라질 수 있습니다.
- 추론 속도와 실제 엣지 기기(스마트폰 등)에서의 동작은 측정하지 않았습니다.
- 데이터 분할 비율(70/15/15)은 논문에 나와 있지 않아 저희가 정했습니다.

## 7. 저작권

원본 코드의 저작권은 Dara Varam에게 있으며 MIT License를 따릅니다([NOTICE.md](NOTICE.md)). 이 저장소의 스크립트와 문서는 과제 수행을 위해 9조가 작성했습니다.
