"""
Example script to test the trained model locally
"""

import sys
from pathlib import Path
import torch
import pickle
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))


def load_model():
    """Load the trained model and tokenizer"""
    model_path = "models/best_model"
    label_mapping_path = "models/label_mapping.pkl"
    
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    with open(label_mapping_path, 'rb') as f:
        label_mapping = pickle.load(f)
    
    model.eval()
    print(f"Model loaded! Categories: {len(label_mapping)}")
    
    return model, tokenizer, label_mapping


def predict(text, model, tokenizer, label_mapping):
    """Make a prediction"""
    # Tokenize
    inputs = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )
    
    # Predict
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)
        
        confidence, predicted_class = torch.max(probabilities, dim=-1)
        confidence = confidence.item()
        predicted_class = predicted_class.item()
    
    predicted_category = label_mapping[predicted_class]
    
    return predicted_category, confidence


def main():
    """Test the model with example texts"""
    model, tokenizer, label_mapping = load_model()
    
    # Test examples
    examples = [
        "Tesla stock surges after quarterly earnings beat expectations",
        "New COVID-19 vaccine shows promising results in clinical trials",
        "Lakers win NBA championship in thrilling game 7",
        "Apple announces new iPhone with revolutionary camera technology",
        "President announces new economic policy to boost job growth",
        "Scientists discover new species in Amazon rainforest",
        "Netflix releases new season of popular series",
        "Earthquake hits California, no major damage reported"
    ]
    
    print("\n=== Testing Model ===\n")
    
    for text in examples:
        category, confidence = predict(text, model, tokenizer, label_mapping)
        print(f"Text: {text[:60]}...")
        print(f"Category: {category} (confidence: {confidence:.4f})\n")


if __name__ == "__main__":
    main()
