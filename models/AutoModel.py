from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_PATH = "./models/resume_score_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained("resume_score_model")


def predict_score(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        outputs = model(**inputs)

    score = outputs.logits.squeeze().item()

    # clamp between 0-100
    score = max(0, min(100, int(score)))

    return score