# Quick Start Guide

## 🚀 Get Started in 5 Steps

### Step 1: Setup Environment (5 minutes)
```bash
# Run the setup script
./setup.sh

# Or manually:
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2: Download Dataset (2 minutes)
```bash
# Option A: Using Kaggle API
pip install kaggle
kaggle datasets download -d rmisra/news-category-dataset
unzip news-category-dataset.zip -d data/

# Option B: Manual download from
# https://www.kaggle.com/datasets/rmisra/news-category-dataset
# Place News_Category_Dataset_v3.json in data/ folder
```

### Step 3: Prepare Data (5 minutes)
```bash
python src/data_preparation.py
```

**Output:**
- `data/train.csv` - Training data
- `data/val.csv` - Validation data
- `models/label_mapping.pkl` - Category mappings

### Step 4: Train Model (1-4 hours)
```bash
python src/train.py
```

**Time:**
- GPU: 1-2 hours
- CPU: 3-4 hours

**Output:**
- `models/best_model/` - Trained model
- `models/best_model/metrics.json` - Performance metrics

### Step 5: Run API (1 minute)
```bash
uvicorn api.main:app --reload
```

**Test it:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Apple announces new iPhone with revolutionary features"}'
```

## 📊 Expected Results

After training, you should see:
- **Accuracy:** 70-85%
- **F1-Score:** 0.65-0.80
- **API Response Time:** < 1 second

## 🎯 Example Predictions

| Input Text | Predicted Category | Confidence |
|------------|-------------------|------------|
| "Stock market hits record high" | Business | 0.92 |
| "New COVID vaccine approved" | Health | 0.88 |
| "Lakers win championship" | Sports | 0.95 |
| "iPhone 15 released" | Tech | 0.87 |
| "Election results announced" | Politics | 0.91 |

## 🔍 Verify Everything Works

```bash
# 1. Check data was prepared
ls data/
# Should see: train.csv, val.csv, News_Category_Dataset_v3.json

# 2. Check model was trained
ls models/best_model/
# Should see: config.json, pytorch_model.bin, tokenizer files

# 3. Check API is running
curl http://localhost:8000/health
# Should return: {"status": "healthy", "model_loaded": true}

# 4. Check database
sqlite3 inference.db "SELECT COUNT(*) FROM inference_logs;"
# Should return number of predictions made
```

## 💡 Tips

- **Use GPU:** Training on CPU takes 3-4 hours. Use Google Colab for free GPU.
- **Start Small:** Test with a subset of data first (modify `data_preparation.py`).
- **Monitor Training:** Watch the console for accuracy/loss metrics.
- **Test API:** Use Swagger UI at http://localhost:8000/docs

## 🐛 Common Issues

**"Model not found"**
→ Run `python src/train.py` first

**"Dataset not found"**
→ Download dataset and place in `data/` folder

**"Out of memory"**
→ Reduce batch_size in `src/train.py` (line 107)

**"Slow training"**
→ Use GPU or reduce dataset size for testing

## 📚 Next Steps

1. ✅ Complete the 5 steps above
2. 📊 Review metrics in `models/best_model/metrics.json`
3. 🧪 Test API with different news headlines
4. 💾 Check database: `sqlite3 inference.db`
5. 📝 Customize and improve the model
6. 🚀 Deploy to production (optional)

---

**Need Help?** Check the main [README.md](README.md) for detailed documentation.
