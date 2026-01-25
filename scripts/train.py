import json
import os
import pandas as pd
import torch

from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments
)

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary"
    )
    accuracy = accuracy_score(labels, predictions)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }


class SentimentDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=128
        )
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


def main():
    os.makedirs("model_output", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    print("Loading data...")
    train_df = pd.read_csv("data/processed/train.csv").head(2000)
    test_df = pd.read_csv("data/processed/test.csv").head(500)


    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    train_dataset = SentimentDataset(
        train_df["text"].tolist(),
        train_df["label"].tolist(),
        tokenizer
    )

    test_dataset = SentimentDataset(
        test_df["text"].tolist(),
        test_df["label"].tolist(),
        tokenizer
    )

    print("Loading BERT model...")
    model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=2
    )

    training_args = TrainingArguments(
    output_dir="results",
    eval_strategy="epoch",
    save_strategy="no",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=1,
    logging_steps=100,
    report_to="none"
)


    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics
    )

    print("Starting training...")
    trainer.train()

    print("Evaluating model...")
    metrics = trainer.evaluate()

    final_metrics = {
        "accuracy": metrics["eval_accuracy"],
        "precision": metrics["eval_precision"],
        "recall": metrics["eval_recall"],
        "f1_score": metrics["eval_f1_score"]
    }

    with open("results/metrics.json", "w") as f:
        json.dump(final_metrics, f, indent=2)

    run_summary = {
        "hyperparameters": {
            "model_name": "bert-base-uncased",
            "learning_rate": 2e-5,
            "batch_size": 8,
            "num_epochs": 1
        },
        "final_metrics": {
            "accuracy": final_metrics["accuracy"],
            "f1_score": final_metrics["f1_score"]
        }
    }

    with open("results/run_summary.json", "w") as f:
        json.dump(run_summary, f, indent=2)

    print("Saving model...")
    model.save_pretrained("model_output")
    tokenizer.save_pretrained("model_output")

    print("Training completed successfully")


if __name__ == "__main__":
    main()
