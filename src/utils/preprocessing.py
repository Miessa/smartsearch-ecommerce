"""
Text Preprocessing Utilities

Handles:
- Text cleaning
- Tokenization
- Vocabulary building
- Dataset preparation for Word2Vec training

Author: Michel Wilfred Essono
"""

import re
import string
from collections import Counter
from typing import List, Tuple, Dict
import numpy as np


class Tokenizer:
    """
    Tokenizer for text preprocessing.
    
    Handles:
    - Lowercasing
    - Punctuation removal
    - Special character handling
    - Vocabulary building
    """
    
    def __init__(
        self,
        lowercase=True,
        remove_punctuation=True,
        min_word_freq=5,
        max_vocab_size=None
    ):
        """
        Initialize tokenizer.
        
        Args:
            lowercase (bool): Convert text to lowercase
            remove_punctuation (bool): Remove punctuation
            min_word_freq (int): Minimum frequency for word to be in vocab
            max_vocab_size (int): Maximum vocabulary size (None = unlimited)
        """
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.min_word_freq = min_word_freq
        self.max_vocab_size = max_vocab_size
        
        self.word2idx = {}
        self.idx2word = {}
        self.word_counts = Counter()
        self.vocab_size = 0
        
    def clean_text(self, text: str) -> str:
        """
        Clean raw text.
        
        Args:
            text (str): Raw input text
            
        Returns:
            str: Cleaned text
        """
        # Convert to lowercase
        if self.lowercase:
            text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Handle contractions (don't → do not)
        contractions = {
            "don't": "do not",
            "can't": "cannot",
            "won't": "will not",
            "i'm": "i am",
            "you're": "you are",
            "it's": "it is",
            "that's": "that is",
            "isn't": "is not",
            "aren't": "are not",
            "wasn't": "was not",
            "weren't": "were not",
            "haven't": "have not",
            "hasn't": "has not",
            "hadn't": "had not",
            "wouldn't": "would not",
            "couldn't": "could not",
            "shouldn't": "should not",
        }
        
        for contraction, expansion in contractions.items():
            text = text.replace(contraction, expansion)
        
        # Remove punctuation
        if self.remove_punctuation:
            text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text (str): Input text
            
        Returns:
            list: List of tokens
        """
        text = self.clean_text(text)
        tokens = text.split()
        return tokens
    
    def fit_on_texts(self, texts: List[str]):
        """
        Build vocabulary from texts.
        
        Args:
            texts (list): List of text documents
        """
        print("Building vocabulary...")
        
        # Count all words
        for text in texts:
            tokens = self.tokenize(text)
            self.word_counts.update(tokens)
        
        print(f"Total unique words before filtering: {len(self.word_counts)}")
        
        # Filter by minimum frequency
        filtered_words = [
            word for word, count in self.word_counts.items()
            if count >= self.min_word_freq
        ]
        
        # Limit vocabulary size if specified
        if self.max_vocab_size:
            # Keep most frequent words
            filtered_words = sorted(
                filtered_words,
                key=lambda w: self.word_counts[w],
                reverse=True
            )[:self.max_vocab_size]
        
        # Build word2idx and idx2word
        self.word2idx = {word: idx for idx, word in enumerate(filtered_words)}
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        self.vocab_size = len(self.word2idx)
        
        print(f"Vocabulary size after filtering: {self.vocab_size}")
        print(f"Most common words: {self.word_counts.most_common(10)}")
    
    def texts_to_sequences(self, texts: List[str]) -> List[List[int]]:
        """
        Convert texts to sequences of word indices.
        
        Unknown words are skipped.
        
        Args:
            texts (list): List of text documents
            
        Returns:
            list: List of sequences (each sequence is list of indices)
        """
        sequences = []
        
        for text in texts:
            tokens = self.tokenize(text)
            sequence = [
                self.word2idx[token]
                for token in tokens
                if token in self.word2idx
            ]
            if sequence:  # Only add non-empty sequences
                sequences.append(sequence)
        
        return sequences
    
    def sequence_to_text(self, sequence: List[int]) -> str:
        """
        Convert sequence of indices back to text.
        
        Args:
            sequence (list): List of word indices
            
        Returns:
            str: Reconstructed text
        """
        words = [self.idx2word.get(idx, '<UNK>') for idx in sequence]
        return ' '.join(words)
    
    def get_word_counts(self) -> Counter:
        """Get word frequency counts."""
        return self.word_counts
    
    def save_vocab(self, filepath: str):
        """Save vocabulary to file."""
        import pickle
        
        vocab_data = {
            'word2idx': self.word2idx,
            'idx2word': self.idx2word,
            'word_counts': self.word_counts,
            'vocab_size': self.vocab_size
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(vocab_data, f)
        
        print(f"Vocabulary saved to {filepath}")
    
    @classmethod
    def load_vocab(cls, filepath: str):
        """Load vocabulary from file."""
        import pickle
        
        with open(filepath, 'rb') as f:
            vocab_data = pickle.load(f)
        
        tokenizer = cls()
        tokenizer.word2idx = vocab_data['word2idx']
        tokenizer.idx2word = vocab_data['idx2word']
        tokenizer.word_counts = vocab_data['word_counts']
        tokenizer.vocab_size = vocab_data['vocab_size']
        
        print(f"Vocabulary loaded from {filepath}")
        print(f"Vocabulary size: {tokenizer.vocab_size}")
        
        return tokenizer


def prepare_training_data(
    products_data: List[Dict],
    tokenizer: Tokenizer
) -> Tuple[List[List[int]], Counter]:
    """
    Prepare product data for Word2Vec training.
    
    Combines product titles and descriptions into sentences.
    
    Args:
        products_data (list): List of product dictionaries
        tokenizer (Tokenizer): Fitted tokenizer
        
    Returns:
        tuple: (sentences, word_counts)
            - sentences: List of tokenized sentences (as index sequences)
            - word_counts: Word frequency counter
    """
    print("Preparing training data...")
    
    # Extract texts
    texts = []
    for product in products_data:
        # Title is very important - include it twice for emphasis
        title = product.get('title', '')
        description = product.get('description', '')
        
        # Add title as separate sentence
        if title:
            texts.append(title)
        
        # Add combined text
        combined = f"{title} {description}"
        if combined.strip():
            texts.append(combined)
    
    print(f"Total texts: {len(texts)}")
    
    # Convert to sequences
    sentences = tokenizer.texts_to_sequences(texts)
    
    # Get word counts for negative sampling distribution
    word_counts = Counter()
    for sentence in sentences:
        word_counts.update(sentence)
    
    print(f"Total sentences: {len(sentences)}")
    print(f"Average sentence length: {np.mean([len(s) for s in sentences]):.1f}")
    
    return sentences, word_counts


def split_train_val(
    sentences: List[List[int]],
    val_split: float = 0.1,
    seed: int = 42
) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Split sentences into train and validation sets.
    
    Args:
        sentences (list): List of sentences
        val_split (float): Fraction for validation
        seed (int): Random seed
        
    Returns:
        tuple: (train_sentences, val_sentences)
    """
    np.random.seed(seed)
    indices = np.random.permutation(len(sentences))
    
    split_idx = int(len(sentences) * (1 - val_split))
    
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    train_sentences = [sentences[i] for i in train_indices]
    val_sentences = [sentences[i] for i in val_indices]
    
    print(f"Train sentences: {len(train_sentences)}")
    print(f"Val sentences: {len(val_sentences)}")
    
    return train_sentences, val_sentences


if __name__ == "__main__":
    print("Preprocessing utilities loaded successfully!")
    
    # Example usage
    texts = [
        "This is a great laptop for students.",
        "The laptop has excellent battery life.",
        "Perfect computer for everyday use."
    ]
    
    tokenizer = Tokenizer(min_word_freq=1)
    tokenizer.fit_on_texts(texts)
    
    sequences = tokenizer.texts_to_sequences(texts)
    print(f"\nExample sequences: {sequences}")
    print(f"Vocabulary: {tokenizer.word2idx}")
