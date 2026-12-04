"""저장소의 QAT 코드가 실제로 양자화 층을 만드는지 확인한다.

저장소 코드(Model_Preparation.py 217~245줄)는 quantize_annotate_layer로 층에 표시만 하고
quantize_apply를 호출하지 않는다. 이 스크립트는 저장소와 같은 방식으로 MobileViT-V2-050
모델을 만든 뒤, 다음 두 경우의 층 종류를 센다.

  1) 저장소 코드 그대로 (annotate만)  -> QuantizeAnnotate 층 수, 양자화 층(QuantizeWrapper 등) 수
  2) 비교용으로 quantize_apply를 적용한 경우 -> 양자화 층 수

사용법: python scripts/check_qat_layers.py
(사전학습 가중치를 내려받으므로 인터넷 연결이 필요하다. 학습은 하지 않는다.)
"""
import collections
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
import tensorflow_model_optimization as tfmot
from keras_cv_attention_models import mobilevit

# --- 저장소와 같은 모델 구성 (분류 클래스 9개) ---
base_model = mobilevit.MobileViT_V2_050(input_shape=(256, 256, 3), num_classes=0)
top = GlobalAveragePooling2D()(base_model.output)
mid = Dense(1024, activation="relu")(top)
drop = Dropout(0.3)(mid)
out = Dense(9, name="output", activation="softmax")(drop)
model = keras.Model(inputs=base_model.input, outputs=out)
for layer in base_model.layers:
    layer.trainable = False
print("파라미터 수:", f"{model.count_params():,}")

# --- 저장소의 QAT 코드와 같은 표시(annotate) ---
def apply_quantization(layer):
    if isinstance(layer, tf.keras.layers.Conv2D) or isinstance(layer, tf.keras.layers.Dense):
        return tfmot.quantization.keras.quantize_annotate_layer(layer)
    return layer

annotated = tf.keras.models.clone_model(model, clone_function=apply_quantization)

def count(m):
    c = collections.Counter(type(l).__name__ for l in m.layers)
    return {k: v for k, v in c.items() if "Quantize" in k}

ann = count(annotated)
print("[1] 저장소 코드 그대로 (annotate만):", ann if ann else "Quantize 관련 층 없음")
print("    -> 실제 양자화 층(QuantizeWrapper*, QuantizeLayer) 수:",
      sum(v for k, v in ann.items() if k != "QuantizeAnnotate"))

# 사전학습 가중치가 복제 후에도 유지되는지 확인
w0 = [w for w in model.weights if "kernel" in w.name][0].numpy()
w1 = [w for w in annotated.weights if "kernel" in w.name][0].numpy()
print("    -> 사전학습 가중치 유지:", bool(np.allclose(w0, w1)))

# --- 비교: quantize_apply 적용 ---
try:
    with tfmot.quantization.keras.quantize_scope():
        applied = tfmot.quantization.keras.quantize_apply(annotated)
    app = count(applied)
    print("[2] quantize_apply 적용 시:", app)
    print("    -> 실제 양자화 층 수:", sum(app.values()))
except Exception as e:  # 일부 층 구성은 quantize_apply가 지원하지 않을 수 있다
    print("[2] quantize_apply 적용 실패:", type(e).__name__, str(e)[:300])
