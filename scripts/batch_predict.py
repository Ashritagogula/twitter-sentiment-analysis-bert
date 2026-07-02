import argparse
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification


TEXT_COLUMN_ALIASES = (
    "text",
    "tweet",
    "tweet_text",
    "full_text",
    "content",
    "message",
    "body",
)


def resolve_text_column(df, requested_column=None):
    columns_by_lower = {column.lower(): column for column in df.columns}

    if requested_column:
        exact_match = columns_by_lower.get(requested_column.lower())
        if exact_match:
            return exact_match
        raise ValueError(
            f"Text column '{requested_column}' not found. "
            f"Available columns: {', '.join(df.columns)}"
        )

    for alias in TEXT_COLUMN_ALIASES:
        if alias in columns_by_lower:
            return columns_by_lower[alias]

    raise ValueError(
        "Input CSV must contain a text column. "
        f"Tried: {', '.join(TEXT_COLUMN_ALIASES)}"
    )


def main(input_file, output_file, text_column=None):
    model_path = "model_output"

    df = pd.read_csv(input_file)
    resolved_text_column = resolve_text_column(df, text_column)

    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)
    model.eval()

    sentiments = []
    confidences = []

    for text in df[resolved_text_column].fillna("").astype(str).tolist():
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
    parser.add_argument(
        "--text-column",
        default=None,
        help="Optional CSV column to classify. Defaults to common text aliases.",
    )

    args = parser.parse_args()
    main(args.input_file, args.output_file, args.text_column)
