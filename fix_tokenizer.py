#!/usr/bin/env python3
"""
Download and save tokenizer for the trained model
"""
from transformers import AutoTokenizer

print("Downloading DistilBERT tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

print("Saving tokenizer to models/best_model/...")
tokenizer.save_pretrained("models/best_model")

print("Tokenizer saved successfully!")
print("\nTokenizer files:")
import os
for file in os.listdir("models/best_model"):
    if any(x in file for x in ["tokenizer", "vocab", "special"]):
        print(f"  - {file}")
