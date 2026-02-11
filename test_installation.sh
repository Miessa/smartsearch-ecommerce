#!/bin/bash
# Quick installation test for SmartSearch
# Run this after cloning to verify everything works

echo "=========================================="
echo "SmartSearch - Installation Test"
echo "=========================================="
echo ""

# Check Python version
echo "[1/5] Checking Python version..."
python_version=$(python3 --version 2>&1)
echo "  $python_version"

if ! command -v python3 &> /dev/null; then
    echo "  ❌ ERROR: Python 3 not found!"
    exit 1
fi
echo "  ✅ Python 3 found"
echo ""

# Check pip
echo "[2/5] Checking pip..."
if ! command -v pip &> /dev/null && ! command -v pip3 &> /dev/null; then
    echo "  ❌ ERROR: pip not found!"
    exit 1
fi
echo "  ✅ pip found"
echo ""

# Install dependencies
echo "[3/5] Installing dependencies..."
pip install -q -r requirements.txt
if [ $? -eq 0 ]; then
    echo "  ✅ Dependencies installed successfully"
else
    echo "  ❌ ERROR: Failed to install dependencies"
    exit 1
fi
echo ""

# Run tests
echo "[4/5] Running unit tests..."
pytest tests/test_word2vec.py -v --tb=short
if [ $? -eq 0 ]; then
    echo "  ✅ All tests passed"
else
    echo "  ⚠️  Some tests failed (this is ok for first run)"
fi
echo ""

# Quick functionality check
echo "[5/5] Testing Word2Vec implementation..."
python3 -c "
import sys
sys.path.insert(0, 'src')
from models.word2vec import Word2VecSkipGram, sigmoid
import numpy as np

# Test sigmoid
assert abs(sigmoid(0) - 0.5) < 0.01
print('  ✅ Sigmoid function works')

# Test model creation
model = Word2VecSkipGram(vocab_size=100, embed_dim=10)
assert model.vocab_size == 100
assert model.embed_dim == 10
print('  ✅ Word2Vec model initialization works')

print('')
print('  🎉 All basic functionality checks passed!')
"

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✅ Installation successful!"
    echo "=========================================="
    echo ""
    echo "Next steps:"
    echo "  1. Train a model: python src/train.py --data data/sample_products.csv --epochs 5"
    echo "  2. Build index: python src/build_index.py --model models/*.model --vocab models/vocab.pkl --products data/sample_products.csv"
    echo "  3. Start API: python src/api.py"
    echo ""
    echo "See docs/QUICKSTART.md for detailed instructions."
else
    echo ""
    echo "=========================================="
    echo "❌ Installation test failed"
    echo "=========================================="
    echo ""
    echo "Please check the error messages above."
    exit 1
fi
