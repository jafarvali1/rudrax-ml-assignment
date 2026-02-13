#!/bin/bash
# Docker run script for News Classification System

set -e

echo "================================================"
echo "News Classification System - Docker Setup"
echo "================================================"

# Function to print plain output
print_status() {
    echo "[PASS] $1"
}

print_warning() {
    echo "[WARNING] $1"
}

print_error() {
    echo "[FAIL] $1"
}

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    print_error "Docker is not installed. Please install Docker first."
    exit 1
fi

if ! command -v docker-compose &> /dev/null && ! docker compose version &> /dev/null; then
    print_error "Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

print_status "Docker and Docker Compose are installed"

# Check if model exists
if [ ! -f "models/best_model/model.safetensors" ] && [ ! -f "models/best_model/pytorch_model.bin" ]; then
    print_warning "Model not found. You need to train the model first."
    echo ""
    echo "Options:"
    echo "  1. Train locally: python3 src/train.py"
    echo "  2. Train with Docker: docker-compose --profile training up trainer"
    echo ""
    read -p "Do you want to train the model now with Docker? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        print_status "Starting model training..."
        docker-compose --profile training up trainer
        print_status "Training complete!"
    else
        print_error "Cannot start API without a trained model. Exiting."
        exit 1
    fi
fi

print_status "Model found!"

# Check if data exists
if [ ! -f "data/train.csv" ] || [ ! -f "data/val.csv" ]; then
    print_warning "Processed data not found."
    read -p "Do you want to prepare data now with Docker? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        print_status "Preparing data..."
        docker-compose --profile setup up data-prep
        print_status "Data preparation complete!"
    fi
fi

# Build and start the API
print_status "Building Docker image..."
docker-compose build api

print_status "Starting API service..."
docker-compose up -d api

# Wait for service to be healthy
print_status "Waiting for API to be ready..."
sleep 5

# Check health
MAX_RETRIES=12
RETRY_COUNT=0
while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        print_status "API is healthy and ready!"
        break
    fi
    RETRY_COUNT=$((RETRY_COUNT + 1))
    echo "Waiting for API to start... ($RETRY_COUNT/$MAX_RETRIES)"
    sleep 5
done

if [ $RETRY_COUNT -eq $MAX_RETRIES ]; then
    print_error "API failed to start. Check logs with: docker-compose logs api"
    exit 1
fi

echo ""
echo "================================================"
print_status "News Classification API is running!"
echo "================================================"
echo ""
echo "API Endpoints:"
echo "  - API Documentation: http://localhost:8000/docs"
echo "  - Health Check:      http://localhost:8000/health"
echo "  - Predictions:       http://localhost:8000/predict"
echo ""
echo "Useful Commands:"
echo "  - View logs:         docker-compose logs -f api"
echo "  - Stop service:      docker-compose down"
echo "  - Restart service:   docker-compose restart api"
echo "  - Run tests:         python3 test_api.py"
echo ""
echo "Test the API:"
echo '  curl -X POST "http://localhost:8000/predict" \'
echo '    -H "Content-Type: application/json" \'
echo '    -d '"'"'{"text": "Tesla stock surges after earnings"}'"'"
echo ""
