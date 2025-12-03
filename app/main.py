from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from PIL import Image
import torch

import base64
from io import BytesIO

from app.model import load_model
from app.utils import preprocess_image, predict_single, LABELS

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(device=device)

app = FastAPI()
app.mount("/styles", StaticFiles(directory="app/styles"), name="styles")

templates = Jinja2Templates(directory="app/templates")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    image = Image.open(file.file).convert("L")

    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()

    tensor = preprocess_image(image)

    pred_class, confidence = predict_single(model, tensor, device)
    label_name = LABELS[pred_class]
    confidence_pct = round(confidence * 100, 2)

    result_text = f"{label_name} with {confidence_pct}% confidence using CNN Model"

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": result_text,
            "confidence": confidence_pct,
            "uploaded_image": img_str
        }
    )