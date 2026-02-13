#!/bin/bash

# Setup script for News Category Classification project

echo "=== News Category Classification - Setup Script ==="
echo ""

# Check Python version
echo "Checking Python version..."
python --version

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python -m venv venv

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

# Create necessary directories
echo ""
echo "Creating directories..."
mkdir -p data models notebooks

echo ""
echo "=== Setup Complete! ==="
echo ""
echo "Next steps:"
echo "1. Download the dataset from Kaggle:"
echo "   kaggle datasets download -d rmisra/news-category-dataset"
echo "   unzip news-category-dataset.zip -d data/"
echo ""
echo "2. Prepare the data:"
echo "   python src/data_preparation.py"
echo ""
echo "3. Train the model:"
echo "   python src/train.py"
echo ""
echo "4. Start the API:"
echo "   uvicorn api.main:app --reload"
echo ""
