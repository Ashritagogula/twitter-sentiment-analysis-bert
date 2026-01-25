import pandas as pd
from transformers import BertTokenizer
from sklearn.model_selection import train_test_split


def main():
    print("Loading processed data...")
    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    print("Loading BERT tokenizer...")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    print("Tokenizing sample text...")
    sample = tokenizer(
        train_df["text"].iloc[0],
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    print("Sample tokenized output:")
    print(sample)


if __name__ == "__main__":
    main()
