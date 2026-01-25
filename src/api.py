from fastapi import FastAPI
from pydantic import BaseModel
from transformers import BertTokenizer, BertForSequenceClassification
import torch
import torch.nn.functional as F

app = FastAPI()

MODEL_PATH = "model_output"

tokenizer = None
model = None


class PredictRequest(BaseModel):
    text: str


@app.on_event("startup")
def load_model():
    global tokenizer, model
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict_sentiment(request: PredictRequest):
    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    probs = F.softmax(logits, dim=1)
    confidence, predicted_class = torch.max(probs, dim=1)

    sentiment_map = {
        0: "negative",
        1: "positive"
    }

    return {
        "sentiment": sentiment_map[predicted_class.item()],
        "confidence": float(confidence.item())
    }
