import re
import pandas as pd
from datasets import load_dataset


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text.strip()


def main():
    print("Loading dataset...")
    dataset = load_dataset("imdb")

    print("Cleaning training data...")
    train_texts = [clean_text(t) for t in dataset["train"]["text"]]
    train_labels = dataset["train"]["label"]

    print("Cleaning test data...")
    test_texts = [clean_text(t) for t in dataset["test"]["text"]]
    test_labels = dataset["test"]["label"]

    train_df = pd.DataFrame({
        "text": train_texts,
        "label": train_labels
    })

    test_df = pd.DataFrame({
        "text": test_texts,
        "label": test_labels
    })

    print("Saving cleaned data...")
    train_df.to_csv("data/processed/train.csv", index=False)
    test_df.to_csv("data/processed/test.csv", index=False)

    print("Preprocessing completed successfully")


if __name__ == "__main__":
    main()
