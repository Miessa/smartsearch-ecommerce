#!/usr/bin/env python3
"""
Training script for Word2Vec model on e-commerce product data.

Usage:
    python src/train.py --data data/products.csv \
                        --embed-dim 300 \
                        --epochs 20 \
                        --output models/word2vec.model

Author: Michel Wilfred Essono
"""

import argparse
import pandas as pd
import json
import time
from pathlib import Path

from models.word2vec import Word2VecSkipGram
from utils.preprocessing import Tokenizer, prepare_training_data, split_train_val


def load_products(filepath):
    """
    Load products from CSV or JSON file.
    
    Expected columns:
    - product_id: Unique identifier
    - title: Product title
    - description: Product description (optional)
    - price: Product price (optional)
    - category: Product category (optional)
    """
    file_extension = Path(filepath).suffix.lower()
    
    if file_extension == '.csv':
        df = pd.read_csv(filepath)
    elif file_extension == '.json':
        df = pd.read_json(filepath, lines=True)
    else:
        raise ValueError(f"Unsupported file format: {file_extension}")
    
    # Convert to list of dicts
    products = df.to_dict('records')
    
    print(f"Loaded {len(products)} products from {filepath}")
    
    return products


def main():
    parser = argparse.ArgumentParser(
        description='Train Word2Vec model on product corpus'
    )
    
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Path to products CSV/JSON file'
    )
    
    parser.add_argument(
        '--embed-dim',
        type=int,
        default=300,
        help='Embedding dimension (default: 300)'
    )
    
    parser.add_argument(
        '--window',
        type=int,
        default=10,
        help='Context window size (default: 10)'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=20,
        help='Number of training epochs (default: 20)'
    )
    
    parser.add_argument(
        '--lr',
        type=float,
        default=0.025,
        help='Learning rate (default: 0.025)'
    )
    
    parser.add_argument(
        '--negatives',
        type=int,
        default=15,
        help='Number of negative samples (default: 15)'
    )
    
    parser.add_argument(
        '--min-freq',
        type=int,
        default=5,
        help='Minimum word frequency (default: 5)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='models/word2vec.model',
        help='Output model path (default: models/word2vec.model)'
    )
    
    parser.add_argument(
        '--vocab-output',
        type=str,
        default='models/vocab.pkl',
        help='Output vocabulary path (default: models/vocab.pkl)'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("SMARTSEARCH - WORD2VEC TRAINING")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Data file: {args.data}")
    print(f"  Embedding dimension: {args.embed_dim}")
    print(f"  Context window: {args.window}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Negative samples: {args.negatives}")
    print(f"  Min word frequency: {args.min_freq}")
    print(f"  Output model: {args.output}")
    print()
    
    # Create output directories
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.vocab_output).parent.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Load products
    print("[1/5] Loading products...")
    products = load_products(args.data)
    
    # Step 2: Build vocabulary
    print("\n[2/5] Building vocabulary...")
    tokenizer = Tokenizer(
        lowercase=True,
        remove_punctuation=True,
        min_word_freq=args.min_freq
    )
    
    # Extract all texts
    texts = []
    for product in products:
        title = product.get('title', '')
        description = product.get('description', '')
        if title:
            texts.append(title)
        if description:
            texts.append(description)
    
    tokenizer.fit_on_texts(texts)
    
    # Save vocabulary
    tokenizer.save_vocab(args.vocab_output)
    
    # Step 3: Prepare training data
    print("\n[3/5] Preparing training data...")
    sentences, word_counts = prepare_training_data(products, tokenizer)
    
    # Step 4: Initialize and train model
    print("\n[4/5] Initializing Word2Vec model...")
    model = Word2VecSkipGram(
        vocab_size=tokenizer.vocab_size,
        embed_dim=args.embed_dim,
        lr=args.lr,
        n_negatives=args.negatives,
        window=args.window
    )
    
    # Build distributions for subsampling and negative sampling
    model.build_vocab_distributions(word_counts)
    
    print("\n[5/5] Training model...")
    print(f"  Total sentences: {len(sentences)}")
    print(f"  Vocabulary size: {tokenizer.vocab_size}")
    print()
    
    start_time = time.time()
    
    losses = model.train(
        sentences=sentences,
        epochs=args.epochs,
        verbose=True
    )
    
    training_time = time.time() - start_time
    
    # Save model
    print(f"\nSaving model to {args.output}...")
    model.save(args.output)
    
    # Print summary
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Training time: {training_time/60:.1f} minutes")
    print(f"Final loss: {losses[-1]:.4f}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Embedding dimension: {args.embed_dim}")
    print()
    
    # Test some word similarities
    print("Testing word similarities...")
    print()
    
    test_words = ['laptop', 'phone', 'wireless', 'comfortable', 'new']
    
    for word in test_words:
        if word in tokenizer.word2idx:
            word_idx = tokenizer.word2idx[word]
            similar = model.most_similar(word_idx, topk=5)
            
            print(f"  '{word}' similar to:")
            for sim_idx, score in similar:
                sim_word = tokenizer.idx2word[sim_idx]
                print(f"    - {sim_word} ({score:.3f})")
            print()
    
    print("Model ready for use!")
    print(f"Load with: Word2VecSkipGram.load('{args.output}')")
    print()


if __name__ == '__main__':
    main()
