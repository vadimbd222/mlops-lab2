import mlflow
import mlflow.sklearn
import numpy as np
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Drift_Retraining_Pipeline")

X_train = np.load("X_train.npy")
y_train = np.load("y_train.npy")
X_test = np.load("X_test.npy")

def check_drift(ref_data, cur_data, threshold=0.05):
    drifted = 0
    for i in range(ref_data.shape[1]):
        _, p_val = ks_2samp(ref_data[:, i], cur_data[:, i])
        if p_val < threshold:
            drifted += 1
    return drifted > 0, drifted

def run_pipeline(new_data, scenario):
    print(f"\n--- Сценарий: {scenario} ---")
    is_drift, count = check_drift(X_train, new_data)
    if not is_drift:
        print("Дрейф данных не обнаружен. Переобучение не требуется.")
        return
    print(f"⚠️ ОБНАРУЖЕН ДРЕЙФ (изменилось признаков: {count})! Запускаем переобучение...")
    with mlflow.start_run(run_name="Auto_Retrain_On_Drift"):
        model = RandomForestClassifier(n_estimators=120, max_depth=7, random_state=42)
        model.fit(new_data, y_train[:len(new_data)])
        acc = accuracy_score(y_train[:len(new_data)], model.predict(new_data))
        mlflow.log_param("trigger", "data_drift")
        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(
            model,
            "model",
            registered_model_name="drift_protected_model",
            serialization_format="cloudpickle"
        )
        print(f"✅ Новая модель обучена (Accuracy={acc:.4f}) и зарегистрирована в MLflow!")

run_pipeline(X_test, "Нормальные данные")

X_drifted = X_train.copy()
X_drifted[:, :3] += 2.5
run_pipeline(X_drifted, "Сдвинутые данные (Data Drift)")
