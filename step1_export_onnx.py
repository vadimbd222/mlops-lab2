import pickle
import numpy as np
import onnxruntime as rt
from skl2onnx import to_onnx
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# 1. Генерируем данные и обучаем модель
X, y = make_classification(n_samples=2000, n_features=20, random_state=42)
X = X.astype(np.float32)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
model.fit(X_train, y_train)

# Сохраняем исходную модель и данные для следующих шагов
with open("baseline_model.pkl", "wb") as f:
    pickle.dump(model, f)
np.save("X_train.npy", X_train)
np.save("X_test.npy", X_test)
np.save("y_train.npy", y_train)

# 2. Конвертируем модель в формат ONNX
onx = to_onnx(model, X_train[:1], options={"zipmap": False})
with open("model.onnx", "wb") as f:
    f.write(onx.SerializeToString())

# 3. Проверяем совпадение предсказаний (Baseline vs ONNX)
base_probs = model.predict_proba(X_test[:10])
sess = rt.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name
onnx_probs = sess.run(None, {input_name: X_test[:10]})[1]

is_close = np.allclose(base_probs, onnx_probs, atol=1e-5)
print("Модель успешно экспортирована в model.onnx!")
print("Предсказания совпадают (np.allclose):", is_close)
