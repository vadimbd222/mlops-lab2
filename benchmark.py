import time
import numpy as np
import requests

X_test = np.load("X_test.npy")
URL = "http://127.0.0.1:8090"


def run_test(endpoint: str, batch_size: int, num_requests: int):
    payload = {"instances": X_test[:batch_size].tolist()}
    requests.post(f"{URL}{endpoint}", json=payload)
    latencies = []
    start_total = time.perf_counter()
    for _ in range(num_requests):
        t0 = time.perf_counter()
        requests.post(f"{URL}{endpoint}", json=payload)
        latencies.append((time.perf_counter() - t0) * 1000)
    total_time = time.perf_counter() - start_total
    return np.mean(latencies), (batch_size * num_requests) / total_time

print("Запуск замеров скорости...\n")
for name, ep, b, n in [
    ("Baseline (по 1 шт, 500 запр.)", "/predict_baseline", 1, 500),
    ("ONNX (по 1 шт, 500 запр.)", "/predict_onnx", 1, 500),
    ("Baseline (батч 10, 50 запр.)", "/predict_baseline", 10, 50),
    ("ONNX (батч 10, 50 запр.)", "/predict_onnx", 10, 50),
]:
    lat, rps = run_test(ep, b, n)
    print(f"{name:<32} | Latency: {lat:>6.2f} мс | RPS: {rps:>7.1f}")
