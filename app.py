import pickle
import numpy as np
import onnxruntime as rt
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="ONNX vs Baseline Benchmark")

with open("baseline_model.pkl", "rb") as f:
    baseline_model = pickle.load(f)

sess = rt.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name

class BatchRequest(BaseModel):
    instances: list[list[float]]

@app.post("/predict_baseline")
def predict_baseline(req: BatchRequest):
    data = np.array(req.instances, dtype=np.float32)
    preds = baseline_model.predict(data)
    return {"predictions": preds.tolist()}

@app.post("/predict_onnx")
def predict_onnx(req: BatchRequest):
    data = np.array(req.instances, dtype=np.float32)
    preds = sess.run(None, {input_name: data})[0]
    return {"predictions": preds.tolist()}
