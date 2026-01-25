import argparse
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification


def main(input_file, output_file):
    model_path = "model_output"

    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)
    model.eval()

    df = pd.read_csv(input_file)

    sentiments = []
    confidences = []

    for text in df["text"].tolist():
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        with torch.no_grad():
            outputs = model(**inputs)

        probs = F.softmax(outputs.logits, dim=1)
        confidence, predicted_class = torch.max(probs, dim=1)

        sentiment_map = {0: "negative", 1: "positive"}

        sentiments.append(sentiment_map[predicted_class.item()])
        confidences.append(float(confidence.item()))

    df["predicted_sentiment"] = sentiments
    df["confidence"] = confidences

    df.to_csv(output_file, index=False)
    print(f"Predictions saved to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-file", required=True)

    args = parser.parse_args()
    main(args.input_file, args.output_file)
