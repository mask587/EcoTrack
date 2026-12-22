import io
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image

app = FastAPI(title="EcoSort")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
TIPS = {
    "cardboard": {"bin": "Dry / Recyclable", "color": "blue", "tip": "Flatten it and keep it dry."},
    "glass": {"bin": "Recyclable", "color": "blue", "tip": "Rinse it and handle broken glass carefully."},
    "metal": {"bin": "Recyclable", "color": "blue", "tip": "Rinse cans and place them in the dry recyclable bin."},
    "paper": {"bin": "Dry / Recyclable", "color": "blue", "tip": "Keep it clean and dry. Greasy paper is not recyclable."},
    "plastic": {"bin": "Recyclable", "color": "blue", "tip": "Rinse it and place it in the dry recyclable bin."},
    "trash": {"bin": "General waste", "color": "gray", "tip": "Put it in the general waste bin."},
}

sess = ort.InferenceSession("model/waste_model.onnx", providers=["CPUExecutionProvider"])
INPUT_NAME = sess.get_inputs()[0].name

@app.get("/api/health")
def health():
    return {"ok": True}

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    try:
        im = Image.open(io.BytesIO(await file.read())).convert("RGB").resize((224, 224))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image")
    x = np.expand_dims(np.array(im, dtype=np.float32), 0)
    p = sess.run(None, {INPUT_NAME: x})[0][0]
    i = int(p.argmax())
    label = CLASSES[i]
    return {
        "label": label,
        "confidence": float(p[i]),
        "scores": {c: float(v) for c, v in zip(CLASSES, p)},
        **TIPS[label],
    }

app.mount("/", StaticFiles(directory="static", html=True), name="static")
