"""
Model Training Script for News Category Classification
Fine-tunes a transformer model (DistilBERT or BERT) on the news dataset
"""

import os
import torch
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NewsClassificationTrainer:
    """Handles model training and evaluation"""
    
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        max_length: int = 128,
        output_dir: str = "models/best_model"
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.output_dir = output_dir
        self.tokenizer = None
        self.model = None
        self.num_labels = None
        
    def load_data(self, train_path: str = "data/train.csv", val_path: str = "data/val.csv"):
        """Load preprocessed training and validation data"""
        logger.info("Loading training and validation data")
        
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        
        # Get number of unique labels
        self.num_labels = train_df['label'].nunique()
        logger.info(f"Number of labels: {self.num_labels}")
        
        # Convert to HuggingFace Dataset format
        train_dataset = Dataset.from_pandas(train_df[['text', 'label']])
        val_dataset = Dataset.from_pandas(val_df[['text', 'label']])
        
        return train_dataset, val_dataset
    
    def setup_tokenizer(self):
        """Initialize the tokenizer"""
        logger.info(f"Loading tokenizer: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
    def tokenize_function(self, examples):
        """Tokenize text data"""
        return self.tokenizer(
            examples['text'],
            padding='max_length',
            truncation=True,
            max_length=self.max_length
        )
    
    def setup_model(self):
        """Initialize the model for sequence classification"""
        logger.info(f"Loading model: {self.model_name}")
        
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels
        )
        
        logger.info(f"Model loaded with {self.num_labels} output classes")
    
    def compute_metrics(self, eval_pred):
        """Compute evaluation metrics"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        accuracy = accuracy_score(labels, predictions)
        f1_macro = f1_score(labels, predictions, average='macro')
        f1_weighted = f1_score(labels, predictions, average='weighted')
        
        return {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted
        }
    
    def train(
        self,
        train_dataset,
        val_dataset,
        num_epochs: int = 3,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        warmup_steps: int = 500
    ):
        """Train the model"""
        logger.info("Starting model training")
        
        # Tokenize datasets
        logger.info("Tokenizing datasets...")
        train_dataset = train_dataset.map(self.tokenize_function, batched=True)
        val_dataset = val_dataset.map(self.tokenize_function, batched=True)
        
        # Set format for PyTorch
        train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
        val_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=warmup_steps,
            learning_rate=learning_rate,
            weight_decay=0.01,
            logging_dir=f'{self.output_dir}/logs',
            logging_steps=100,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_weighted",
            greater_is_better=True,
            save_total_limit=2,
            report_to="none"  # Disable wandb/tensorboard
        )
        
        # Initialize Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=self.compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
        )
        
        # Train
        logger.info("Training started...")
        trainer.train()
        
        # Save the best model
        logger.info(f"Saving model to {self.output_dir}")
        trainer.save_model(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        
        return trainer
    
    def evaluate(self, trainer, val_dataset):
        """Evaluate the model and generate detailed metrics"""
        logger.info("Evaluating model on validation set")
        
        # Get predictions
        predictions = trainer.predict(val_dataset)
        pred_labels = np.argmax(predictions.predictions, axis=1)
        true_labels = predictions.label_ids
        
        # Calculate metrics
        accuracy = accuracy_score(true_labels, pred_labels)
        f1_macro = f1_score(true_labels, pred_labels, average='macro')
        f1_weighted = f1_score(true_labels, pred_labels, average='weighted')
        
        logger.info(f"\n=== Evaluation Results ===")
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"F1-Score (Macro): {f1_macro:.4f}")
        logger.info(f"F1-Score (Weighted): {f1_weighted:.4f}")
        
        # Save metrics
        metrics = {
            'accuracy': float(accuracy),
            'f1_macro': float(f1_macro),
            'f1_weighted': float(f1_weighted)
        }
        
        with open(f'{self.output_dir}/metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Metrics saved to {self.output_dir}/metrics.json")
        
        return metrics


def main():
    """Main training pipeline"""
    logger.info("=== News Category Classification Training ===")
    
    # Initialize trainer
    trainer_obj = NewsClassificationTrainer(
        model_name="distilbert-base-uncased",
        max_length=128,
        output_dir="models/best_model"
    )
    
    # Load data
    train_dataset, val_dataset = trainer_obj.load_data()
    
    # Setup tokenizer and model
    trainer_obj.setup_tokenizer()
    trainer_obj.setup_model()
    
    # Train
    trainer = trainer_obj.train(
        train_dataset,
        val_dataset,
        num_epochs=3,
        batch_size=16,
        learning_rate=2e-5
    )
    
    # Evaluate
    metrics = trainer_obj.evaluate(trainer, val_dataset)
    
    logger.info("Training complete!")
    logger.info(f"Final metrics: {metrics}")


if __name__ == "__main__":
    main()
