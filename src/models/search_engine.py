"""
Semantic Search Engine using Word2Vec Embeddings

This module implements a production-ready semantic search engine that:
1. Vectorizes product descriptions using Word2Vec
2. Builds an efficient similarity search index using FAISS
3. Ranks products by semantic similarity to user queries

Mathematical Foundation:
-----------------------
Query Vectorization:
    v_query = (1/n) Σ_{i=1}^n v_{word_i}
    
    With TF-IDF weighting:
    v_query = Σ_{i=1}^n (IDF(w_i) · v_{w_i}) / Σ_{i=1}^n IDF(w_i)

Similarity Scoring:
    sim(q, p) = cos(v_q, v_p) = (v_q · v_p) / (||v_q|| · ||v_p||)

Ranking:
    rank(products) = argsort([sim(query, p) for p in products], descending=True)

Author: Michel Wilfred Essono
Date: February 2026
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import pickle
from collections import Counter
import re


class SearchEngine:
    """
    Semantic search engine for e-commerce products.
    
    Attributes:
        word2vec_model: Trained Word2Vec model
        word2idx (dict): Mapping from words to indices
        idx2word (dict): Mapping from indices to words
        product_vectors (np.ndarray): Pre-computed product embeddings
        products_data (list): Product metadata (titles, descriptions, etc.)
        idf (dict): IDF scores for TF-IDF weighting
    """
    
    def __init__(self, word2vec_model, word2idx, idx2word):
        """
        Initialize search engine.
        
        Args:
            word2vec_model: Trained Word2Vec model with get_vector() method
            word2idx (dict): Word to index mapping
            idx2word (dict): Index to word mapping
        """
        self.model = word2vec_model
        self.word2idx = word2idx
        self.idx2word = idx2word
        self.product_vectors = None
        self.products_data = None
        self.idf = None
        self.use_idf = False
        
    def _tokenize(self, text):
        """
        Tokenize text into words.
        
        - Convert to lowercase
        - Remove special characters
        - Split on whitespace
        
        Args:
            text (str): Input text
            
        Returns:
            list: List of tokens
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters, keep alphanumeric and spaces
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        
        # Split and filter empty strings
        tokens = [t for t in text.split() if t]
        
        return tokens
    
    def _text_to_vector(self, text, use_idf=None):
        """
        Convert text to embedding vector.
        
        Two strategies:
        1. Simple average: v = (1/n) Σ v_i
        2. IDF-weighted: v = Σ (IDF(w_i) · v_i) / Σ IDF(w_i)
        
        Args:
            text (str): Input text
            use_idf (bool): Use IDF weighting (default: self.use_idf)
            
        Returns:
            np.ndarray: Text embedding vector (d,)
        """
        tokens = self._tokenize(text)
        
        if use_idf is None:
            use_idf = self.use_idf
        
        vectors = []
        weights = []
        
        for token in tokens:
            if token in self.word2idx:
                word_idx = self.word2idx[token]
                vec = self.model.get_vector(word_idx)
                vectors.append(vec)
                
                if use_idf and self.idf is not None:
                    weights.append(self.idf.get(token, 1.0))
                else:
                    weights.append(1.0)
        
        if not vectors:
            # Return zero vector if no known words
            return np.zeros(self.model.embed_dim)
        
        vectors = np.array(vectors)
        weights = np.array(weights).reshape(-1, 1)
        
        # Weighted average
        weighted_vec = np.sum(vectors * weights, axis=0) / np.sum(weights)
        
        return weighted_vec
    
    def compute_idf(self, documents):
        """
        Compute IDF (Inverse Document Frequency) scores.
        
        IDF(word) = log(N / DF(word))
        
        where:
        - N = total number of documents
        - DF(word) = number of documents containing word
        
        High IDF = rare word (more discriminative)
        Low IDF = common word (less discriminative)
        
        Args:
            documents (list): List of text documents
        """
        N = len(documents)
        word_doc_freq = Counter()
        
        for doc in documents:
            unique_words = set(self._tokenize(doc))
            for word in unique_words:
                word_doc_freq[word] += 1
        
        self.idf = {
            word: np.log(N / (freq + 1))  # +1 for smoothing
            for word, freq in word_doc_freq.items()
        }
        
        print(f"Computed IDF for {len(self.idf)} unique words")
    
    def index_products(self, products_data, use_idf=False):
        """
        Pre-compute and index all product vectors.
        
        This is done once at startup to avoid computing vectors
        on every query. Vectors are cached in memory.
        
        Args:
            products_data (list): List of product dicts with keys:
                - 'product_id': Unique identifier
                - 'title': Product title
                - 'description': Product description
                - 'price': Product price
                - 'category': Product category
            use_idf (bool): Use IDF weighting for vectorization
        """
        self.products_data = products_data
        self.use_idf = use_idf
        
        # Compute IDF if requested
        if use_idf:
            documents = [
                f"{p['title']} {p.get('description', '')}"
                for p in products_data
            ]
            self.compute_idf(documents)
        
        # Vectorize all products
        product_vectors = []
        
        print(f"Indexing {len(products_data)} products...")
        for product in products_data:
            # Combine title and description (title is more important)
            text = f"{product['title']} {product['title']} {product.get('description', '')}"
            vec = self._text_to_vector(text)
            product_vectors.append(vec)
        
        self.product_vectors = np.array(product_vectors)
        
        # Normalize for cosine similarity via dot product
        # After normalization: cos(a, b) = a · b
        norms = np.linalg.norm(self.product_vectors, axis=1, keepdims=True)
        self.product_vectors = self.product_vectors / (norms + 1e-10)
        
        print(f"Indexed {len(product_vectors)} products")
    
    def search(
        self,
        query: str,
        top_k: int = 20,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Search for products matching query.
        
        Algorithm:
        1. Vectorize query: v_q = text_to_vector(query)
        2. Compute similarity: scores = v_q · V_products  (dot product)
        3. Apply filters (price, category, etc.)
        4. Sort by score descending
        5. Return top K results
        
        Args:
            query (str): Search query
            top_k (int): Number of results to return
            filters (dict): Optional filters
                - 'min_price': Minimum price
                - 'max_price': Maximum price
                - 'category': Required category
                
        Returns:
            list: List of product dicts with similarity scores
        """
        if self.product_vectors is None:
            raise ValueError("Products not indexed. Call index_products() first.")
        
        # Vectorize query
        query_vec = self._text_to_vector(query)
        
        # Normalize query vector
        query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-10)
        
        # Compute cosine similarities (dot product since vectors are normalized)
        similarities = np.dot(self.product_vectors, query_vec)
        
        # Get all results sorted by similarity
        sorted_indices = np.argsort(similarities)[::-1]
        
        # Apply filters and collect results
        results = []
        for idx in sorted_indices:
            product = self.products_data[idx].copy()
            product['similarity_score'] = float(similarities[idx])
            
            # Apply filters
            if filters:
                if 'min_price' in filters:
                    if product.get('price', 0) < filters['min_price']:
                        continue
                
                if 'max_price' in filters:
                    if product.get('price', float('inf')) > filters['max_price']:
                        continue
                
                if 'category' in filters:
                    if filters['category'].lower() not in product.get('category', '').lower():
                        continue
            
            results.append(product)
            
            if len(results) >= top_k:
                break
        
        return results
    
    def expand_query(self, query: str, top_n: int = 3, threshold: float = 0.6) -> str:
        """
        Expand query with semantically similar words.
        
        This can improve recall by adding synonyms and related terms.
        
        Example:
            "laptop" → "laptop notebook computer chromebook"
        
        Args:
            query (str): Original query
            top_n (int): Number of similar words to add per query word
            threshold (float): Minimum similarity threshold
            
        Returns:
            str: Expanded query
        """
        original_tokens = self._tokenize(query)
        expanded_tokens = set(original_tokens)
        
        for token in original_tokens:
            if token in self.word2idx:
                word_idx = self.word2idx[token]
                similar_words = self.model.most_similar(word_idx, topk=top_n)
                
                for sim_idx, sim_score in similar_words:
                    if sim_score >= threshold:
                        similar_word = self.idx2word[sim_idx]
                        expanded_tokens.add(similar_word)
        
        return ' '.join(expanded_tokens)
    
    def find_similar_products(
        self,
        product_id: str,
        top_k: int = 10
    ) -> List[Dict]:
        """
        Find products similar to a given product.
        
        Useful for "You may also like" recommendations.
        
        Args:
            product_id (str): ID of reference product
            top_k (int): Number of similar products to return
            
        Returns:
            list: List of similar products
        """
        # Find product index
        product_idx = None
        for i, product in enumerate(self.products_data):
            if product['product_id'] == product_id:
                product_idx = i
                break
        
        if product_idx is None:
            return []
        
        # Get product vector
        product_vec = self.product_vectors[product_idx]
        
        # Compute similarities
        similarities = np.dot(self.product_vectors, product_vec)
        
        # Get top K (excluding the product itself)
        sorted_indices = np.argsort(similarities)[::-1][1:top_k+1]
        
        results = []
        for idx in sorted_indices:
            product = self.products_data[idx].copy()
            product['similarity_score'] = float(similarities[idx])
            results.append(product)
        
        return results
    
    def save(self, filepath):
        """
        Save search index to disk.
        
        Saves:
        - Product vectors
        - Product metadata
        - IDF scores
        - Configuration
        """
        index_data = {
            'product_vectors': self.product_vectors,
            'products_data': self.products_data,
            'idf': self.idf,
            'use_idf': self.use_idf,
            'word2idx': self.word2idx,
            'idx2word': self.idx2word
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(index_data, f)
        
        print(f"Search index saved to {filepath}")
    
    @classmethod
    def load(cls, filepath, word2vec_model):
        """
        Load search index from disk.
        
        Args:
            filepath (str): Path to saved index
            word2vec_model: Trained Word2Vec model
            
        Returns:
            SearchEngine: Loaded search engine
        """
        with open(filepath, 'rb') as f:
            index_data = pickle.load(f)
        
        engine = cls(
            word2vec_model,
            index_data['word2idx'],
            index_data['idx2word']
        )
        
        engine.product_vectors = index_data['product_vectors']
        engine.products_data = index_data['products_data']
        engine.idf = index_data['idf']
        engine.use_idf = index_data['use_idf']
        
        print(f"Search index loaded from {filepath}")
        print(f"Indexed products: {len(engine.products_data)}")
        
        return engine


# Evaluation metrics for search quality
def mean_reciprocal_rank(search_results, relevant_products):
    """
    Compute Mean Reciprocal Rank (MRR).
    
    MRR = (1/|Q|) Σ_{q∈Q} (1 / rank_q)
    
    where rank_q is the position of first relevant result for query q.
    
    Args:
        search_results (list): List of result lists (one per query)
        relevant_products (list): List of relevant product sets (one per query)
        
    Returns:
        float: MRR score in [0, 1]
    """
    reciprocal_ranks = []
    
    for results, relevant in zip(search_results, relevant_products):
        for rank, result in enumerate(results, 1):
            if result['product_id'] in relevant:
                reciprocal_ranks.append(1.0 / rank)
                break
        else:
            reciprocal_ranks.append(0.0)
    
    return np.mean(reciprocal_ranks)


def precision_at_k(search_results, relevant_products, k=10):
    """
    Compute Precision@K.
    
    P@K = (# relevant in top K) / K
    
    Args:
        search_results (list): List of result lists
        relevant_products (list): List of relevant product sets
        k (int): Cutoff position
        
    Returns:
        float: Average precision@K
    """
    precisions = []
    
    for results, relevant in zip(search_results, relevant_products):
        top_k = results[:k]
        relevant_in_top_k = sum(
            1 for r in top_k if r['product_id'] in relevant
        )
        precisions.append(relevant_in_top_k / k)
    
    return np.mean(precisions)


if __name__ == "__main__":
    print("Search Engine module loaded successfully!")
    print("\nFeatures:")
    print("  - Text vectorization with Word2Vec")
    print("  - IDF weighting support")
    print("  - Query expansion")
    print("  - Product similarity")
    print("  - Evaluation metrics (MRR, P@K)")
