"""INT8 모델 진단: 입력/출력 양자화 설정과 예측 클래스 분포를 F32 모델과 비교한다.

사용법 ((venv) 켜진 상태):
    python scripts/diag_int8.py <test 폴더> <모델 폴더>
    예) python scripts/diag_int8.py C:/Users/me/Desktop/labelled_images/data/test C:/Users/me/Desktop/iot/models
"""
import collections, sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

if len(sys.argv) != 3:
    sys.exit(__doc__)
TEST_DIR, MODELS = sys.argv[1], sys.argv[2]
IMG = 256

gen = ImageDataGenerator(rescale=1. / 255).flow_from_directory(
    TEST_DIR, target_size=(IMG, IMG), batch_size=32, shuffle=False)
print("class index:", gen.class_indices)
images, labels = next(gen)  # first 32 test images (all from class 0, Angiectasia)
gen.reset()

def load(tag):
    it = tf.lite.Interpreter(model_path=f"{MODELS}/({tag})MobileViT_V2_050.tflite")
    it.allocate_tensors()
    return it

def run(it, x):
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    if inp["dtype"] == np.uint8:
        x = (x * 255).astype(np.uint8)          # same as Model_Testing.py
    it.set_tensor(inp["index"], x[np.newaxis])
    it.invoke()
    return it.get_tensor(out["index"])[0]

f32, i8 = load("F32"), load("I8")
for name, it in [("F32", f32), ("I8", i8)]:
    d_in, d_out = it.get_input_details()[0], it.get_output_details()[0]
    print(f"[{name}] input  dtype={d_in['dtype'].__name__} quant(scale, zero_point)={d_in['quantization']}")
    print(f"[{name}] output dtype={d_out['dtype'].__name__} quant(scale, zero_point)={d_out['quantization']}")

print("\n첫 5장 출력 비교 (F32 확률 vs I8 원시 출력)")
for k in range(5):
    a, b = run(f32, images[k]), run(i8, images[k])
    print(f"img{k}: F32 argmax={a.argmax()} max={a.max():.2f} | I8 argmax={b.argmax()} raw={b.tolist()}")

# prediction distribution over the whole test set
pred = {"F32": collections.Counter(), "I8": collections.Counter()}
seen = 0
for xb, yb in gen:
    for k in range(xb.shape[0]):
        pred["F32"][int(run(f32, xb[k]).argmax())] += 1
        pred["I8"][int(run(i8, xb[k]).argmax())] += 1
    seen += xb.shape[0]
    if seen >= gen.samples:
        break
print("\n예측 클래스 분포 (클래스 번호: 장수)")
for name in pred:
    print(name, dict(sorted(pred[name].items())))
