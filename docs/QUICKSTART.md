# Quick Start Guide

This guide will help you get SmartSearch up and running in minutes.

## Prerequisites

- Python 3.8 or higher
- pip package manager
- 2GB RAM minimum (4GB recommended)

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/smartsearch-ecommerce.git
cd smartsearch-ecommerce
```

### 2. Create virtual environment

```bash
python -m venv venv

# On Linux/Mac:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Quick Demo with Sample Data

We've included sample product data to get you started quickly.

### Step 1: Train Word2Vec Model

```bash
python src/train.py \
    --data data/sample_products.csv \
    --embed-dim 50 \
    --epochs 10 \
    --output models/word2vec_demo.model
```

**Expected output:**
```
======================================================================
SMARTSEARCH - WORD2VEC TRAINING
======================================================================

Configuration:
  Data file: data/sample_products.csv
  Embedding dimension: 50
  Epochs: 10
  ...

Epoch 1/10 - Loss: 8.3421 - LR: 0.025000
Epoch 2/10 - Loss: 6.8912 - LR: 0.022500
...
Epoch 10/10 - Loss: 4.2134 - LR: 0.012500

Model saved to models/word2vec_demo.model
```

### Step 2: Build Search Index

```bash
python src/build_index.py \
    --model models/word2vec_demo.model \
    --vocab models/vocab.pkl \
    --products data/sample_products.csv \
    --output models/search_index_demo.pkl
```

### Step 3: Start API Server

```bash
python src/api.py \
    --model models/word2vec_demo.model \
    --index models/search_index_demo.pkl \
    --port 5000
```

The API will start on `http://localhost:5000`.

### Step 4: Test the API

Open a new terminal and try these queries:

**Search for products:**
```bash
curl -X POST http://localhost:5000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "wireless headphones", "top_k": 5}'
```

**Expected response:**
```json
{
  "query": "wireless headphones",
  "results": [
    {
      "product_id": "P001",
      "title": "Wireless Bluetooth Headphones",
      "price": 149.99,
      "similarity_score": 0.91
    },
    {
      "product_id": "P016",
      "title": "Wireless Earbuds Noise Cancelling",
      "price": 129.99,
      "similarity_score": 0.87
    }
  ],
  "count": 5,
  "time_ms": 8.4
}
```

**Find similar products:**
```bash
curl http://localhost:5000/similar/P001?top_k=3
```

**Expand query:**
```bash
curl -X POST http://localhost:5000/expand-query \
  -H "Content-Type: application/json" \
  -d '{"query": "laptop"}'
```

## Using Your Own Data

To use SmartSearch with your own product catalog:

### 1. Prepare your data

Create a CSV file with these columns:
- `product_id`: Unique identifier
- `title`: Product title
- `description`: Product description (optional but recommended)
- `price`: Product price (optional)
- `category`: Product category (optional)

Example:
```csv
product_id,title,description,price,category
PROD001,"Gaming Laptop 16GB","Powerful laptop with RTX 4070...",1299.99,Electronics
PROD002,"Office Chair Ergonomic","Comfortable chair with lumbar...",249.99,Furniture
```

### 2. Train on your data

```bash
python src/train.py \
    --data data/your_products.csv \
    --embed-dim 300 \
    --epochs 20 \
    --output models/your_model.model
```

**Training time estimates:**
- 1,000 products: ~5 minutes
- 10,000 products: ~30 minutes
- 100,000 products: ~3 hours

### 3. Build index

```bash
python src/build_index.py \
    --model models/your_model.model \
    --vocab models/vocab.pkl \
    --products data/your_products.csv \
    --output models/your_index.pkl \
    --use-idf  # Optional: enables IDF weighting
```

### 4. Start serving

```bash
python src/api.py \
    --model models/your_model.model \
    --index models/your_index.pkl \
    --port 5000
```

## Python API Usage

You can also use SmartSearch directly in Python:

```python
from src.models import Word2VecSkipGram, SearchEngine
from src.utils import Tokenizer

# Load model
model = Word2VecSkipGram.load('models/word2vec_demo.model')
tokenizer = Tokenizer.load_vocab('models/vocab.pkl')

# Create search engine
engine = SearchEngine(model, tokenizer.word2idx, tokenizer.idx2word)

# Load and index products
import pandas as pd
products = pd.read_csv('data/sample_products.csv').to_dict('records')
engine.index_products(products)

# Search!
results = engine.search('comfortable running shoes', top_k=5)
for result in results:
    print(f"{result['title']} - Score: {result['similarity_score']:.3f}")
```

## Next Steps

- **Experiment with hyperparameters**: Try different embedding dimensions, window sizes, and negative sample counts
- **Evaluate search quality**: Use the notebooks in `notebooks/` to analyze search performance
- **Deploy to production**: See deployment guide in `docs/DEPLOYMENT.md`
- **Integrate with your app**: Use the REST API or Python library

## Troubleshooting

**Issue: "ModuleNotFoundError"**
- Solution: Make sure you've activated the virtual environment and installed dependencies

**Issue: Training is very slow**
- Solution: Start with smaller `--embed-dim` (e.g., 100 instead of 300) and fewer epochs
- Solution: Use a subset of your data for initial testing

**Issue: Poor search results**
- Solution: Train with more epochs (20-50 instead of 10)
- Solution: Use larger embedding dimension (300 instead of 50)
- Solution: Ensure your product descriptions are detailed and well-written

**Issue: API returns "No results"**
- Solution: Check that words in your query exist in the vocabulary
- Solution: Try using --use-idf flag when building index

## Getting Help

- Check the full documentation in `docs/`
- Open an issue on GitHub
- See example notebooks in `notebooks/`

---

Ready to build something amazing? Let's go! 🚀
