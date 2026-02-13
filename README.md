# News Category Classification

A machine learning system that predicts news categories using a fine-tuned transformer model (DistilBERT), with a FastAPI backend and SQLite database for inference logging.

## Overview

This project fine-tunes a pretrained transformer model on the HuffPost News Category Dataset (~210,000 articles) to classify news into categories like Politics, Business, Sports, Entertainment, Health, Tech, etc.

Key Features:
- Fine-tuned DistilBERT model for text classification
- FastAPI REST API for real-time predictions
- SQLite database for inference logging
- Comprehensive evaluation metrics (Accuracy, F1-score)
- Clean, modular, production-ready code

## Dataset

Name: News Category Dataset (HuffPost)  
Link: https://www.kaggle.com/datasets/rmisra/news-category-dataset  
Size: ~210,000 news articles  
Format: JSON (one article per line)  
Features: headline, short_description, category, date, authors, link

## Model

Model: distilbert-base-uncased  
Type: Transformer-based sequence classification

Hyperparameters:
- Max sequence length: 128 tokens
- Learning rate: 2e-5
- Batch size: 16
- Epochs: 3
- Warmup steps: 500

## Setup Instructions

### Prerequisites
- Python 3.8+
- pip
- (Optional) GPU for faster training
- Docker and Docker Compose (for containerized deployment)

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd ml-assignment-rudrax
```

### 2. Build and Run with Docker Compose

To build and start the API service:
```bash
docker-compose build api
docker-compose up -d api
```

To run data preparation or training in Docker:
```bash
# Prepare data (creates train.csv, val.csv, label_mapping.pkl)
docker-compose --profile setup up data-prep

# Train the model
docker-compose --profile training up trainer
```

To stop all services:
```bash
docker-compose down
```

### 3. Manual Setup (Optional)

If you prefer running locally without Docker:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Download dataset and place in data/
python src/data_preparation.py
python src/train.py
uvicorn api.main:app --reload
```

## API Usage

The API will be available at: http://localhost:8000

### API Endpoints

- Health Check: GET /health
- Predict Category: POST /predict
- Get Statistics: GET /stats
- Get Recent Predictions: GET /recent?limit=10

### Example Requests

**Health Check:**
```bash
curl http://localhost:8000/health
```

**Single Prediction:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Tesla stock surges after quarterly earnings beat expectations"}'
```

**Multiple Example Predictions:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "New COVID-19 vaccine shows promising results in clinical trials"}'

curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Lakers win NBA championship in thrilling game 7"}'

curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Apple announces new iPhone with revolutionary camera technology"}'

curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "President announces new economic policy to boost job growth"}'

curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Scientists discover new species in Amazon rainforest"}'

curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Netflix releases new season of popular series"}'

curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Earthquake hits California, no major damage reported"}'
```

**Get Statistics:**
```bash
curl http://localhost:8000/stats
```

**Get Recent Predictions:**
```bash
curl http://localhost:8000/recent?limit=5
```

## Database Structure

Database: SQLite (inference.db)

Table: inference_logs

| Column             | Type      | Description                        |
|--------------------|-----------|------------------------------------|
| id                 | INTEGER   | Primary key (auto-increment)       |
| input_text         | TEXT      | Input text sent to the API         |
| predicted_category | TEXT      | Model's predicted category         |
| confidence         | REAL      | Prediction confidence (0-1)        |
| created_at         | TIMESTAMP | Timestamp of prediction            |

To view the database:
```bash
sqlite3 inference.db "SELECT * FROM inference_logs LIMIT 10;"
```

## Project Structure

```
ml-assignment-rudrax/
├── data/
│   ├── News_Category_Dataset_v3.json    # Downloaded dataset
│   ├── train.csv                        # Processed training data
│   └── val.csv                          # Processed validation data
├── models/
│   ├── best_model/                      # Saved fine-tuned model
│   └── label_mapping.pkl                # Category label mapping
├── src/
│   ├── data_preparation.py              # Data loading & preprocessing
│   ├── train.py                         # Model training script
│   └── utils.py                         # Helper functions
├── api/
│   ├── main.py                          # FastAPI application
│   ├── database.py                      # SQLite operations
│   └── schemas.py                       # Pydantic models
├── inference.db                         # SQLite database
├── requirements.txt                     # Python dependencies
├── docker-compose.yml                   # Docker Compose setup
├── Dockerfile                           # Docker build file
├── README.md                            # Project documentation
```

## Troubleshooting

- If you see "Model not found", run the training step first.
- If you see "Dataset not found", download the dataset and place it in the data/ folder.
- If you get out-of-memory errors, reduce the batch size in src/train.py.
- For slow training, use a machine with a GPU or reduce the dataset size for testing.

## License

This project is for educational purposes as part of a machine learning assignment.
