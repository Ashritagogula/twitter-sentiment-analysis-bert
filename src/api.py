from fastapi import FastAPI
from transformers import BertTokenizer, BertForSequenceClassification
import torch

app = FastAPI()

MODEL_PATH = "model_output"

tokenizer = None
model = None


@app.on_event("startup")
def load_model():
    global tokenizer, model
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()


@app.get("/health")
def health_check():
    return {"status": "ok"}
