#!/usr/bin/env python3
"""
Flask REST API for SmartSearch.

Endpoints:
    GET  /health            - Health check
    POST /search            - Search products
    GET  /similar/<id>      - Find similar products
    POST /expand-query      - Expand query with similar terms

Author: Michel Wilfred Essono
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import argparse
import time

from models.word2vec import Word2VecSkipGram
from models.search_engine import SearchEngine

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend integration

# Global variables (loaded at startup)
search_engine = None
model = None


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'service': 'SmartSearch API',
        'version': '1.0.0'
    })


@app.route('/search', methods=['POST'])
def search():
    """
    Search for products.
    
    Request body:
        {
            "query": "wireless headphones",
            "top_k": 20,
            "filters": {
                "min_price": 0,
                "max_price": 100,
                "category": "Electronics"
            }
        }
    
    Response:
        {
            "query": "wireless headphones",
            "results": [
                {
                    "product_id": "B07Q3K1GG4",
                    "title": "Sony WH-1000XM4...",
                    "price": 348.00,
                    "similarity_score": 0.87
                },
                ...
            ],
            "time_ms": 12.4,
            "count": 20
        }
    """
    start_time = time.time()
    
    # Parse request
    data = request.get_json()
    
    if not data or 'query' not in data:
        return jsonify({'error': 'Missing query parameter'}), 400
    
    query = data['query']
    top_k = data.get('top_k', 20)
    filters = data.get('filters', {})
    
    # Validate
    if not isinstance(query, str) or len(query.strip()) == 0:
        return jsonify({'error': 'Invalid query'}), 400
    
    if not isinstance(top_k, int) or top_k < 1 or top_k > 100:
        return jsonify({'error': 'top_k must be between 1 and 100'}), 400
    
    # Search
    try:
        results = search_engine.search(
            query=query,
            top_k=top_k,
            filters=filters
        )
        
        elapsed_time = (time.time() - start_time) * 1000  # Convert to ms
        
        return jsonify({
            'query': query,
            'results': results,
            'count': len(results),
            'time_ms': round(elapsed_time, 2)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/similar/<product_id>', methods=['GET'])
def find_similar(product_id):
    """
    Find products similar to a given product.
    
    Query parameters:
        - top_k: Number of results (default: 10)
    
    Response:
        {
            "product_id": "B07Q3K1GG4",
            "results": [
                {
                    "product_id": "B08HMWZBXC",
                    "title": "Bose QuietComfort 45...",
                    "similarity_score": 0.84
                },
                ...
            ],
            "count": 10
        }
    """
    top_k = request.args.get('top_k', default=10, type=int)
    
    if top_k < 1 or top_k > 50:
        return jsonify({'error': 'top_k must be between 1 and 50'}), 400
    
    try:
        results = search_engine.find_similar_products(
            product_id=product_id,
            top_k=top_k
        )
        
        return jsonify({
            'product_id': product_id,
            'results': results,
            'count': len(results)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/expand-query', methods=['POST'])
def expand_query():
    """
    Expand query with semantically similar terms.
    
    Request body:
        {
            "query": "laptop",
            "top_n": 3,
            "threshold": 0.6
        }
    
    Response:
        {
            "original_query": "laptop",
            "expanded_query": "laptop notebook computer chromebook ultrabook",
            "added_terms": ["notebook", "computer", "chromebook", "ultrabook"]
        }
    """
    data = request.get_json()
    
    if not data or 'query' not in data:
        return jsonify({'error': 'Missing query parameter'}), 400
    
    query = data['query']
    top_n = data.get('top_n', 3)
    threshold = data.get('threshold', 0.6)
    
    try:
        expanded = search_engine.expand_query(
            query=query,
            top_n=top_n,
            threshold=threshold
        )
        
        original_terms = set(query.lower().split())
        expanded_terms = set(expanded.lower().split())
        added_terms = list(expanded_terms - original_terms)
        
        return jsonify({
            'original_query': query,
            'expanded_query': expanded,
            'added_terms': added_terms
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/stats', methods=['GET'])
def get_stats():
    """Get search engine statistics."""
    return jsonify({
        'indexed_products': len(search_engine.products_data),
        'vocabulary_size': len(search_engine.word2idx),
        'embedding_dimension': model.embed_dim,
        'using_idf': search_engine.use_idf
    })


def main():
    global search_engine, model
    
    parser = argparse.ArgumentParser(description='SmartSearch REST API')
    
    parser.add_argument(
        '--model',
        type=str,
        default='models/word2vec.model',
        help='Path to Word2Vec model'
    )
    
    parser.add_argument(
        '--index',
        type=str,
        default='models/search_index.pkl',
        help='Path to search index'
    )
    
    parser.add_argument(
        '--host',
        type=str,
        default='0.0.0.0',
        help='Host to bind to'
    )
    
    parser.add_argument(
        '--port',
        type=int,
        default=5000,
        help='Port to bind to'
    )
    
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Run in debug mode'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("SMARTSEARCH API")
    print("=" * 70)
    print()
    
    # Load model
    print(f"Loading Word2Vec model from {args.model}...")
    model = Word2VecSkipGram.load(args.model)
    print(f"  Vocabulary: {model.vocab_size} words")
    print(f"  Embedding dimension: {model.embed_dim}")
    print()
    
    # Load search index
    print(f"Loading search index from {args.index}...")
    search_engine = SearchEngine.load(args.index, model)
    print()
    
    print("=" * 70)
    print(f"API server starting on http://{args.host}:{args.port}")
    print("=" * 70)
    print()
    print("Endpoints:")
    print("  GET  /health           - Health check")
    print("  POST /search           - Search products")
    print("  GET  /similar/<id>     - Find similar products")
    print("  POST /expand-query     - Expand query")
    print("  GET  /stats            - Get statistics")
    print()
    
    # Run server
    app.run(
        host=args.host,
        port=args.port,
        debug=args.debug
    )


if __name__ == '__main__':
    main()
