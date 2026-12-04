#!/usr/bin/env bash
# 학습으로 만든 TFLite 모델 4개(F32, F16, I8, QAT)를 테스트 데이터로 평가하고
# 정확도, F1-score, 파일 크기(MB = 바이트 / 1024^2)를 출력한다.
#
# 사용법 (make_run_scripts.sh를 먼저 실행해야 함):
#   bash scripts/evaluate_all.sh <원본 저장소 폴더> <모델 저장 폴더> | tee results/test_log.txt
set -euo pipefail

if [ $# -lt 2 ]; then
  sed -n '2,7p' "$0"; exit 1
fi
ORIG="$1"; MODELS="$2"
winpath() { (cd "$1" && (pwd -W 2>/dev/null || pwd)); }
M="$(winpath "$MODELS")"
TEMPLATE="$ORIG/Code/Model_Testing_run.py"
[ -f "$TEMPLATE" ] || { echo "먼저 make_run_scripts.sh를 실행하세요: $TEMPLATE 없음"; exit 1; }

for t in F32 F16 I8 QAT; do
  f="$MODELS/($t)MobileViT_V2_050.tflite"
  [ -f "$f" ] || { echo "===== $t: 파일 없음 ($f)"; continue; }
  sed -e "s#\"/path/to/saved/tflite/models\"#\"$M/($t)MobileViT_V2_050.tflite\"#" "$TEMPLATE" > "$ORIG/Code/_eval_tmp.py"
  size=$(python -c "import os,sys; print(f'{os.path.getsize(sys.argv[1])/1024**2:.2f}')" "$f")
  echo "===== $t (size: ${size} MB) ====="
  python "$ORIG/Code/_eval_tmp.py" 2>/dev/null | grep "TFLite" || echo "  평가 실패: 위 모델 파일을 확인하세요"
done
rm -f "$ORIG/Code/_eval_tmp.py"
