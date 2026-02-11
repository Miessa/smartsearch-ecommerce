#!/usr/bin/env python3
"""
Build search index from trained Word2Vec model and product catalog.

Usage:
    python src/build_index.py --model models/word2vec.model \
                              --vocab models/vocab.pkl \
                              --products data/products.csv \
                              --output models/search_index.pkl

Author: Michel Wilfred Essono
"""

import argparse
import pandas as pd
from pathlib import Path

from models.word2vec import Word2VecSkipGram
from models.search_engine import SearchEngine
from utils.preprocessing import Tokenizer


def load_products(filepath):
    """Load products from CSV or JSON file."""
    file_extension = Path(filepath).suffix.lower()
    
    if file_extension == '.csv':
        df = pd.read_csv(filepath)
    elif file_extension == '.json':
        df = pd.read_json(filepath, lines=True)
    else:
        raise ValueError(f"Unsupported file format: {file_extension}")
    
    products = df.to_dict('records')
    print(f"Loaded {len(products)} products")
    
    return products


def main():
    parser = argparse.ArgumentParser(
        description='Build search index from Word2Vec model'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained Word2Vec model'
    )
    
    parser.add_argument(
        '--vocab',
        type=str,
        required=True,
        help='Path to vocabulary file'
    )
    
    parser.add_argument(
        '--products',
        type=str,
        required=True,
        help='Path to products CSV/JSON file'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='models/search_index.pkl',
        help='Output search index path'
    )
    
    parser.add_argument(
        '--use-idf',
        action='store_true',
        help='Use IDF weighting for vectorization'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("SMARTSEARCH - BUILD SEARCH INDEX")
    print("=" * 70)
    print()
    
    # Load model
    print(f"[1/4] Loading Word2Vec model from {args.model}...")
    model = Word2VecSkipGram.load(args.model)
    
    # Load vocabulary
    print(f"[2/4] Loading vocabulary from {args.vocab}...")
    tokenizer = Tokenizer.load_vocab(args.vocab)
    
    # Load products
    print(f"[3/4] Loading products from {args.products}...")
    products = load_products(args.products)
    
    # Build search engine
    print("[4/4] Building search index...")
    engine = SearchEngine(
        word2vec_model=model,
        word2idx=tokenizer.word2idx,
        idx2word=tokenizer.idx2word
    )
    
    engine.index_products(products, use_idf=args.use_idf)
    
    # Save index
    print(f"\nSaving search index to {args.output}...")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    engine.save(args.output)
    
    print("\n" + "=" * 70)
    print("INDEX BUILD COMPLETE")
    print("=" * 70)
    print(f"Indexed products: {len(products)}")
    print(f"Using IDF weighting: {args.use_idf}")
    print()
    
    # Test search
    print("Testing search engine...")
    print()
    
    test_queries = [
        "wireless headphones",
        "laptop for students",
        "comfortable running shoes"
    ]
    
    for query in test_queries:
        print(f"Query: '{query}'")
        results = engine.search(query, top_k=3)
        
        if results:
            for i, result in enumerate(results, 1):
                print(f"  {i}. {result['title'][:60]}... "
                      f"(score: {result['similarity_score']:.3f})")
        else:
            print("  No results found")
        print()
    
    print("Search engine ready!")
    print(f"Load with: SearchEngine.load('{args.output}', model)")
    print()


if __name__ == '__main__':
    main()
