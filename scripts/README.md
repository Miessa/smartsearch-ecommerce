# Scripts

This directory contains utility scripts for SmartSearch.

## Available Scripts

### generate_demo_data.py

Generates synthetic e-commerce product data for testing and demonstration.

**Usage:**
```bash
python scripts/generate_demo_data.py --output data/demo_products.csv --size 1000
```

**Options:**
- `--output`: Output CSV file path (default: data/demo_products.csv)
- `--size`: Number of products to generate (default: 1000)
- `--seed`: Random seed for reproducibility (default: 42)

**Example:**
```bash
# Generate 5000 products
python scripts/generate_demo_data.py --size 5000

# Generate with custom seed
python scripts/generate_demo_data.py --seed 123 --size 2000
```

## Future Scripts

Planned utility scripts:
- `download_amazon_data.py` - Download real Amazon product dataset
- `evaluate_model.py` - Comprehensive model evaluation
- `benchmark.py` - Performance benchmarking
- `export_to_faiss.py` - Export index to FAISS format
