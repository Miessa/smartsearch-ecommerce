"""
Unit tests for Word2Vec implementation.

Author: Michel Wilfred Essono
"""

import pytest
import numpy as np
from collections import Counter

import sys
sys.path.insert(0, 'src')

from models.word2vec import Word2VecSkipGram, sigmoid


class TestSigmoid:
    """Test sigmoid function."""
    
    def test_sigmoid_zero(self):
        """Test sigmoid(0) = 0.5"""
        assert abs(sigmoid(0) - 0.5) < 1e-6
    
    def test_sigmoid_positive(self):
        """Test sigmoid(large positive) ≈ 1"""
        assert sigmoid(10) > 0.99
    
    def test_sigmoid_negative(self):
        """Test sigmoid(large negative) ≈ 0"""
        assert sigmoid(-10) < 0.01
    
    def test_sigmoid_array(self):
        """Test sigmoid works on arrays."""
        x = np.array([0, 1, -1, 10, -10])
        result = sigmoid(x)
        
        assert result.shape == x.shape
        assert all(0 <= r <= 1 for r in result)


class TestWord2VecSkipGram:
    """Test Word2Vec model."""
    
    @pytest.fixture
    def model(self):
        """Create a small model for testing."""
        return Word2VecSkipGram(
            vocab_size=10,
            embed_dim=5,
            lr=0.01,
            n_negatives=2,
            window=2
        )
    
    def test_initialization(self, model):
        """Test model is initialized correctly."""
        assert model.vocab_size == 10
        assert model.embed_dim == 5
        assert model.W_in.shape == (10, 5)
        assert model.W_out.shape == (10, 5)
    
    def test_build_vocab_distributions(self, model):
        """Test vocabulary distribution building."""
        word_counts = Counter({0: 100, 1: 50, 2: 25, 3: 10, 4: 5})
        
        model.build_vocab_distributions(word_counts)
        
        assert model.word_freq is not None
        assert model.subsample_prob is not None
        assert model.negative_sampling_table is not None
        
        # Frequent words should have lower subsample prob
        assert model.subsample_prob[0] < model.subsample_prob[4]
    
    def test_sample_negative_words(self, model):
        """Test negative word sampling."""
        word_counts = Counter({i: 10 for i in range(10)})
        model.build_vocab_distributions(word_counts)
        
        negatives = model.sample_negative_words(target_word=5, k=3)
        
        assert len(negatives) == 3
        assert 5 not in negatives  # Target word excluded
        assert all(0 <= n < 10 for n in negatives)
    
    def test_train_on_pair(self, model):
        """Test training on a single pair."""
        word_counts = Counter({i: 10 for i in range(10)})
        model.build_vocab_distributions(word_counts)
        
        # Store initial embeddings
        w_in_before = model.W_in.copy()
        w_out_before = model.W_out.copy()
        
        # Train on one pair
        loss = model.train_on_pair(center_word=3, context_word=5)
        
        # Check that loss is positive
        assert loss > 0
        
        # Check that embeddings changed
        assert not np.allclose(model.W_in, w_in_before)
        assert not np.allclose(model.W_out, w_out_before)
    
    def test_train_on_sentence(self, model):
        """Test training on a sentence."""
        word_counts = Counter({i: 10 for i in range(10)})
        model.build_vocab_distributions(word_counts)
        
        sentence = [0, 1, 2, 3, 4]
        loss = model.train_on_sentence(sentence)
        
        assert loss >= 0
    
    def test_get_vector(self, model):
        """Test getting word vector."""
        vec = model.get_vector(5)
        
        assert vec.shape == (5,)
        assert isinstance(vec, np.ndarray)
    
    def test_most_similar(self, model):
        """Test finding most similar words."""
        # Set some known vectors for testing
        model.W_in[0] = np.array([1, 0, 0, 0, 0])
        model.W_in[1] = np.array([0.9, 0.1, 0, 0, 0])
        model.W_in[2] = np.array([0, 0, 1, 0, 0])
        
        similar = model.most_similar(word_idx=0, topk=2)
        
        assert len(similar) == 2
        assert similar[0][0] == 1  # Word 1 should be most similar
        assert 0 <= similar[0][1] <= 1  # Similarity score


class TestTraining:
    """Integration test for training."""
    
    def test_full_training_run(self):
        """Test a full training run on toy data."""
        # Create toy sentences
        sentences = [
            [0, 1, 2, 3],
            [0, 4, 5, 3],
            [1, 5, 6, 7],
            [2, 4, 6, 8],
            [0, 1, 5, 9]
        ]
        
        word_counts = Counter([w for sent in sentences for w in sent])
        
        # Create and train model
        model = Word2VecSkipGram(
            vocab_size=10,
            embed_dim=5,
            window=2
        )
        
        model.build_vocab_distributions(word_counts)
        
        losses = model.train(
            sentences=sentences,
            epochs=3,
            verbose=False
        )
        
        # Check that training ran
        assert len(losses) == 3
        
        # Loss should decrease (or at least not explode)
        assert losses[-1] < losses[0] * 2
        
        # Embeddings should have changed
        assert not np.allclose(model.W_in, 0)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
