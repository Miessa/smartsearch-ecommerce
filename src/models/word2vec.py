"""
Word2Vec Skip-Gram Implementation with Negative Sampling

This module implements the Skip-Gram architecture for learning word embeddings.
The implementation includes:
- Skip-Gram objective with negative sampling
- Subsampling of frequent words
- Dynamic context window
- Efficient gradient computation

Mathematical Background:
------------------------
Given a sequence of words w1, w2, ..., wT, the Skip-Gram model maximizes:

    L = (1/T) Σ_{t=1}^T Σ_{-c≤j≤c, j≠0} log P(w_{t+j} | w_t)

where c is the context window size.

With negative sampling, this becomes:

    L = log σ(v'_{w_O}^T · v_{w_I}) + Σ_{i=1}^k E_{w_i ~ P_n(w)} [log σ(-v'_{w_i}^T · v_{w_I})]

where:
- v_{w_I} is the input vector for the center word
- v'_{w_O} is the output vector for the context word
- k is the number of negative samples
- P_n(w) ∝ U(w)^(3/4) is the noise distribution

Author: Michel Wilfred Essono
Date: February 2026
"""

import numpy as np
import random
from collections import Counter
from tqdm import tqdm
import pickle


def sigmoid(x):
    """
    Numerically stable sigmoid function.
    
    For large positive x: sigmoid(x) ≈ 1
    For large negative x: sigmoid(x) ≈ 0
    
    Args:
        x (np.ndarray): Input array
        
    Returns:
        np.ndarray: Sigmoid output in range (0, 1)
    """
    # Clip to avoid overflow
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))


class Word2VecSkipGram:
    """
    Skip-Gram model with Negative Sampling for learning word embeddings.
    
    Attributes:
        vocab_size (int): Number of unique words in vocabulary
        embed_dim (int): Dimension of word vectors
        lr (float): Learning rate for SGD
        n_negatives (int): Number of negative samples per positive sample
        subsample_threshold (float): Threshold for subsampling frequent words
    """
    
    def __init__(
        self,
        vocab_size,
        embed_dim=300,
        lr=0.025,
        n_negatives=15,
        subsample_threshold=1e-5,
        window=10
    ):
        """
        Initialize Word2Vec model.
        
        Args:
            vocab_size (int): Size of vocabulary
            embed_dim (int): Embedding dimension
            lr (float): Initial learning rate
            n_negatives (int): Number of negative samples
            subsample_threshold (float): Threshold for word subsampling
            window (int): Maximum context window size
        """
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.lr = lr
        self.initial_lr = lr
        self.n_negatives = n_negatives
        self.subsample_threshold = subsample_threshold
        self.window = window
        
        # Initialize embedding matrices
        # Input embeddings (these become our final word vectors)
        self.W_in = (np.random.rand(vocab_size, embed_dim) - 0.5) / embed_dim
        
        # Output embeddings (context word vectors)
        self.W_out = np.zeros((vocab_size, embed_dim))
        
        # Word frequency for subsampling and negative sampling
        self.word_freq = None
        self.subsample_prob = None
        self.negative_sampling_table = None
        
    def build_vocab_distributions(self, word_counts):
        """
        Build distributions for subsampling and negative sampling.
        
        Subsampling: Frequent words are randomly dropped with probability:
            P(drop) = 1 - sqrt(t / f(w))
        where t is threshold and f(w) is word frequency
        
        Negative Sampling: Sample words according to U(w)^(3/4)
        
        Args:
            word_counts (Counter): Word frequency counts
        """
        total_words = sum(word_counts.values())
        self.word_freq = np.zeros(self.vocab_size)
        
        for word_idx, count in word_counts.items():
            self.word_freq[word_idx] = count
        
        # Subsampling probabilities
        # Keep probability: sqrt(t / f) where f is frequency ratio
        freq_ratio = self.word_freq / total_words
        self.subsample_prob = np.sqrt(
            self.subsample_threshold / (freq_ratio + 1e-10)
        )
        self.subsample_prob = np.minimum(self.subsample_prob, 1.0)
        
        # Negative sampling distribution: U(w)^0.75
        # This gives more weight to rare words vs uniform sampling
        sampling_weights = np.power(self.word_freq, 0.75)
        sampling_weights /= sampling_weights.sum()
        
        # Build table for O(1) sampling
        # Table size: 1e8 elements (100M) for good approximation
        table_size = int(1e8)
        self.negative_sampling_table = np.zeros(table_size, dtype=np.int32)
        
        # Fill table: each word gets proportional number of slots
        cumsum = np.cumsum(sampling_weights)
        idx = 0
        for i in range(table_size):
            while cumsum[idx] < (i + 1) / table_size:
                idx += 1
                if idx >= self.vocab_size:
                    idx = self.vocab_size - 1
                    break
            self.negative_sampling_table[i] = idx
    
    def sample_negative_words(self, target_word, k):
        """
        Sample k negative words (not equal to target word).
        
        Args:
            target_word (int): Index of positive context word
            k (int): Number of negative samples
            
        Returns:
            np.ndarray: Array of k negative word indices
        """
        negatives = []
        while len(negatives) < k:
            # Random sample from table
            neg_word = self.negative_sampling_table[
                random.randint(0, len(self.negative_sampling_table) - 1)
            ]
            if neg_word != target_word:
                negatives.append(neg_word)
        return np.array(negatives)
    
    def train_on_pair(self, center_word, context_word):
        """
        Train on a single (center_word, context_word) pair using negative sampling.
        
        Forward pass:
        1. Get center word embedding: h = W_in[center_word]
        2. Compute scores: z_pos = h · W_out[context_word]
        3. Compute scores for negatives: z_neg = h · W_out[negatives]
        
        Loss (negative sampling):
            L = -log σ(z_pos) - Σ_i log σ(-z_neg_i)
        
        Backward pass:
        1. Gradient w.r.t h: ∂L/∂h = (σ(z_pos) - 1) · W_out[context] 
                                      + Σ_i (σ(-z_neg_i) - 1) · (-W_out[neg_i])
        2. Gradient w.r.t W_out: ∂L/∂W_out[word] = ∂L/∂z · h
        
        Args:
            center_word (int): Index of center word
            context_word (int): Index of context word
            
        Returns:
            float: Loss value
        """
        # Sample negative words
        negative_words = self.sample_negative_words(
            context_word, self.n_negatives
        )
        
        # Get embeddings
        h = self.W_in[center_word]  # Center word vector (d,)
        
        # Positive sample
        u_pos = self.W_out[context_word]  # Context word vector (d,)
        score_pos = np.dot(h, u_pos)
        sig_pos = sigmoid(score_pos)
        
        # Negative samples
        u_neg = self.W_out[negative_words]  # (k, d)
        scores_neg = np.dot(u_neg, h)  # (k,)
        sig_neg = sigmoid(-scores_neg)
        
        # Compute loss
        loss = -np.log(sig_pos + 1e-10) - np.sum(np.log(sig_neg + 1e-10))
        
        # Gradients
        # ∂L/∂h for positive sample: (σ(z) - 1) · u_pos
        grad_h = (sig_pos - 1) * u_pos
        
        # ∂L/∂h for negative samples: (1 - σ(-z)) · u_neg
        # Note: 1 - σ(-z) = σ(z), so this is σ(z_neg) · u_neg
        sig_neg_pos = sigmoid(scores_neg)  # σ(z) instead of σ(-z)
        grad_h += np.dot(sig_neg_pos, u_neg)
        
        # Update center word embedding
        self.W_in[center_word] -= self.lr * grad_h
        
        # Update context word embedding (positive)
        grad_u_pos = (sig_pos - 1) * h
        self.W_out[context_word] -= self.lr * grad_u_pos
        
        # Update negative word embeddings
        grad_u_neg = sig_neg_pos.reshape(-1, 1) * h.reshape(1, -1)  # (k, d)
        self.W_out[negative_words] -= self.lr * grad_u_neg
        
        return loss
    
    def train_on_sentence(self, sentence):
        """
        Train on a single sentence.
        
        For each word in sentence:
        1. Decide whether to keep it (subsampling)
        2. Sample dynamic context window size
        3. Train on all (center, context) pairs
        
        Args:
            sentence (list): List of word indices
            
        Returns:
            float: Average loss
        """
        # Subsample sentence
        sentence = [
            word for word in sentence
            if random.random() < self.subsample_prob[word]
        ]
        
        if len(sentence) < 2:
            return 0.0
        
        total_loss = 0.0
        n_pairs = 0
        
        for i, center_word in enumerate(sentence):
            # Dynamic context window
            window_size = random.randint(1, self.window)
            
            # Get context words (within window, excluding center)
            start = max(0, i - window_size)
            end = min(len(sentence), i + window_size + 1)
            
            for j in range(start, end):
                if j != i:
                    context_word = sentence[j]
                    loss = self.train_on_pair(center_word, context_word)
                    total_loss += loss
                    n_pairs += 1
        
        return total_loss / max(n_pairs, 1)
    
    def train(self, sentences, epochs=20, verbose=True):
        """
        Train Word2Vec model on corpus.
        
        Args:
            sentences (list): List of sentences (each sentence is list of word indices)
            epochs (int): Number of training epochs
            verbose (bool): Print training progress
            
        Returns:
            list: Training losses per epoch
        """
        losses = []
        total_sentences = len(sentences)
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            random.shuffle(sentences)
            
            # Learning rate decay: lr = initial_lr · (1 - progress)
            progress = epoch / epochs
            self.lr = self.initial_lr * (1 - progress)
            
            if verbose:
                iterator = tqdm(
                    sentences,
                    desc=f"Epoch {epoch+1}/{epochs}",
                    total=total_sentences
                )
            else:
                iterator = sentences
            
            for sentence in iterator:
                loss = self.train_on_sentence(sentence)
                epoch_loss += loss
            
            avg_loss = epoch_loss / total_sentences
            losses.append(avg_loss)
            
            if verbose:
                print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - LR: {self.lr:.6f}")
        
        return losses
    
    def get_vector(self, word_idx):
        """
        Get embedding vector for a word.
        
        Args:
            word_idx (int): Word index
            
        Returns:
            np.ndarray: Word embedding vector (d,)
        """
        return self.W_in[word_idx]
    
    def most_similar(self, word_idx, topk=10):
        """
        Find most similar words using cosine similarity.
        
        Cosine similarity: cos(θ) = (A · B) / (||A|| · ||B||)
        
        Args:
            word_idx (int): Query word index
            topk (int): Number of similar words to return
            
        Returns:
            list: List of (word_idx, similarity_score) tuples
        """
        query_vec = self.W_in[word_idx]
        
        # Compute cosine similarity with all words
        # Normalize query vector
        query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
        
        # Normalize all vectors
        all_vecs_norm = self.W_in / (
            np.linalg.norm(self.W_in, axis=1, keepdims=True) + 1e-10
        )
        
        # Cosine similarity = dot product of normalized vectors
        similarities = np.dot(all_vecs_norm, query_norm)
        
        # Get top k (excluding the query word itself)
        top_indices = np.argsort(similarities)[::-1][1:topk+1]
        
        return [(idx, similarities[idx]) for idx in top_indices]
    
    def save(self, filepath):
        """Save model to disk."""
        model_data = {
            'W_in': self.W_in,
            'W_out': self.W_out,
            'vocab_size': self.vocab_size,
            'embed_dim': self.embed_dim,
            'word_freq': self.word_freq,
            'subsample_prob': self.subsample_prob,
            'negative_sampling_table': self.negative_sampling_table
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    @classmethod
    def load(cls, filepath):
        """Load model from disk."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        model = cls(
            vocab_size=model_data['vocab_size'],
            embed_dim=model_data['embed_dim']
        )
        model.W_in = model_data['W_in']
        model.W_out = model_data['W_out']
        model.word_freq = model_data['word_freq']
        model.subsample_prob = model_data['subsample_prob']
        model.negative_sampling_table = model_data['negative_sampling_table']
        
        return model


if __name__ == "__main__":
    # Example usage
    print("Word2Vec Skip-Gram implementation loaded successfully!")
    print("\nExample: Training on toy corpus")
    
    # Toy example
    sentences = [
        [0, 1, 2, 3],  # "the cat sat on"
        [0, 4, 5, 3],  # "the dog ran on"
        [1, 5, 6],     # "cat ran fast"
    ]
    
    word_counts = Counter([word for sent in sentences for word in sent])
    
    model = Word2VecSkipGram(vocab_size=7, embed_dim=10, window=2)
    model.build_vocab_distributions(word_counts)
    
    print("Training...")
    losses = model.train(sentences, epochs=5, verbose=False)
    print(f"Final loss: {losses[-1]:.4f}")
    
    print("\nModel ready for use!")
