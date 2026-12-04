#!/usr/bin/env bash
# 원본 저장소의 학습·평가 스크립트에서 경로와 모델 설정만 바꾼 실행용 사본을 만든다.
# 원본 파일(Model_Preparation.py, Model_Testing.py)은 수정하지 않는다.
#
# 사용법 (Git Bash 또는 Linux/macOS 터미널):
#   bash scripts/make_run_scripts.sh <원본 저장소 폴더> <분할 데이터 폴더> <모델 저장 폴더> [EPOCHS]
#   예) bash scripts/make_run_scripts.sh ~/Desktop/iot ~/Desktop/labelled_images/data ~/Desktop/iot/models 15
#
# 만들어지는 파일:
#   <원본 저장소>/Code/Model_Preparation_run.py   학습 → F32 → F16 → INT8 → QAT 변환
#   <원본 저장소>/Code/Model_Testing_run.py       평가 스크립트 (모델 경로는 evaluate_all.sh가 채움)
set -euo pipefail

if [ $# -lt 3 ]; then
  sed -n '2,12p' "$0"; exit 1
fi
ORIG="$1"; DATA="$2"; MODELS="$3"; EP="${4:-15}"

# Windows(Git Bash)에서는 Python이 C:/... 형식 경로를 읽으므로 변환한다.
winpath() { (cd "$1" && (pwd -W 2>/dev/null || pwd)); }
mkdir -p "$MODELS"
D="$(winpath "$DATA")"; M="$(winpath "$MODELS")"

SRC="$ORIG/Code/Model_Preparation.py"
[ -f "$SRC" ] || { echo "원본 파일이 없습니다: $SRC"; exit 1; }

sed -e "s#\"/path/to/training/set\"#\"$D/train\"#" \
    -e "s#\"/path/to/validation/set\$#\"$D/val\"#" \
    -e "s#\"/path/to/testing/set\"#\"$D/test\"#" \
    -e "s#/path_to_save_directory#$M#" \
    -e "s#img_size = 224#img_size = 256#" \
    -e "s#repvit.RepViT_M11(input_shape = (224, 224, 3), num_classes = 0)#mobilevit.MobileViT_V2_050(input_shape = (256, 256, 3), num_classes = 0)#" \
    -e "s#RepViT_M11.tflite#MobileViT_V2_050.tflite#" \
    -e "s#num_epochs = 15#num_epochs = $EP#" \
    -e "s#epochs=15,#epochs=$EP,#" \
    "$SRC" > "$ORIG/Code/Model_Preparation_run.py"

sed -e "s#/path/to/testing/set#$D/test#" \
    -e "s#img_size = 224#img_size = 256#" \
    "$ORIG/Code/Model_Testing.py" > "$ORIG/Code/Model_Testing_run.py"

python -m py_compile "$ORIG/Code/Model_Preparation_run.py" "$ORIG/Code/Model_Testing_run.py"
echo "생성 완료:"
echo "  $ORIG/Code/Model_Preparation_run.py"
echo "  $ORIG/Code/Model_Testing_run.py"
echo "원본과의 차이는 'diff $ORIG/Code/Model_Preparation.py $ORIG/Code/Model_Preparation_run.py'로 확인할 수 있습니다."
