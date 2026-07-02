## Twitter Sentiment Analysis with BERT


```text
This project is an end-to-end Twitter Sentiment Analysis system that classifies text as positive, negative, or neutral using a fine-tuned BERT model.
The model is served through a FastAPI backend, a Streamlit UI, and the entire system is containerized using Docker.
```

### Features

- Fine-tuned BERT model for sentiment classification

- REST API built with FastAPI

- Interactive web interface using Streamlit

- Batch prediction support using CSV files

- Fully containerized using Docker & Docker Compose

- Health checks for reliable service startup

### Tech Stack

- Python

- Hugging Face Transformers

- PyTorch

- FastAPI

- Streamlit

- Docker & Docker Compose

### Project Structure
twitter-sentiment-analysis-bert/
```graphql
twitter-sentiment-analysis-bert/
│
├── scripts/
│   ├── preprocess.py        # Dataset loading and preprocessing
│   └── train.py             # BERT model training script
│
├── src/
│   ├── api.py               # FastAPI application (health & predict endpoints)
│   └── ui.py                # Streamlit UI for sentiment analysis
│
├── model_output/
│   ├── config.json          # Trained model configuration
│   ├── model.safetensors    # Fine-tuned BERT model weights
│   └── tokenizer.json       # Tokenizer files
│
├── requirements.api.txt     # API dependencies
├── requirements.ui.txt      # UI dependencies
│
├── Dockerfile.api            # Dockerfile for FastAPI service
├── Dockerfile.ui             # Dockerfile for Streamlit UI
├── docker-compose.yml        # Multi-container setup (API + UI)
│
├── .env.example              # Environment variable template
├── .gitignore
├── README.md

```

## How to Run
### Preprocess the dataset
python scripts/preprocess.py

### Train the model
python scripts/train.py


This will:

- Fine-tune the BERT model

- Save model files to model_output/

- Generate evaluation metrics in results/

## Start the application (API + UI)
### docker-compose up --build

## Access the Application

- API Documentation:
```bash
http://localhost:8000/docs
```

- Health Check:
```bash
http://localhost:8000/health
```

- Web UI:
```bash
http://localhost:8501
```

## API Endpoints
### Health Check
```bash
GET /health
Response: { "status": "ok" }
```

### Sentiment Prediction
```bash
POST /predict
Request:
{
  "text": "I love this product!"
}

Response:
{
  "sentiment": "positive",
  "confidence": 0.98
}
```

## Batch Prediction
```bash
python scripts/batch_predict.py \
  --input-file data/unseen/predict_data.csv \
  --output-file results/predictions.csv

```

By default the script reads the first matching text column from common social
export names: `text`, `tweet`, `tweet_text`, `full_text`, `content`, `message`,
or `body`. To use a specific CSV column:

```bash
python scripts/batch_predict.py \
  --input-file data/unseen/predict_data.csv \
  --output-file results/predictions.csv \
  --text-column full_text
```

## Model Training Output

- model_output/ – fine-tuned BERT model artifacts

- results/metrics.json – accuracy, precision, recall, F1

- results/run_summary.json – hyperparameters & final metrics

## Project Status

✔ Completed
✔ Fully functional
✔ Ready for evaluation / submission

# Author

Ashrita Gogula
Twitter Sentiment Analysis using BERT – Academic Project
