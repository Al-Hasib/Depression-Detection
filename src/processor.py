
from sklearn.preprocessing import LabelEncoder
import re
from collections import Counter, defaultdict
import pandas as pd
from sklearn.model_selection import train_test_split


class BanglaTextProcessor:
    """Text preprocessing and vocabulary management for Bangla text"""
    
    def __init__(self, min_freq=2, max_vocab_size=50000):
        self.min_freq = min_freq
        self.max_vocab_size = max_vocab_size
        self.vocab = None
        self.word_to_idx = None
        self.idx_to_word = None
        self.label_encoder = LabelEncoder()
        
    def preprocess_bangla_text(self, text):
        """
        Preprocess Bangla text
        
        Args:
            text (str): Input text in Bangla
            
        Returns:
            str: Cleaned text
        """
        if pd.isna(text) or text == '':
            return ''
        
        # Convert to string if not already
        text = str(text)
        
        # Remove English characters and numbers
        text = re.sub(r'[a-zA-Z0-9]', '', text)
        
        # Remove extra whitespaces
        text = ' '.join(text.split())
        
        # Remove punctuation (keeping Bangla punctuation)
        text = re.sub(r'[^\u0980-\u09FF\s]', '', text)
        
        return text.strip()
    
    def build_vocab(self, texts):
        """Build vocabulary from texts"""
        
        # Preprocess all texts
        processed_texts = [self.preprocess_bangla_text(text) for text in texts]
        
        # Count word frequencies
        word_freq = Counter()
        for text in processed_texts:
            words = text.split()
            word_freq.update(words)
        
        # Filter by minimum frequency
        filtered_words = {word for word, freq in word_freq.items() if freq >= self.min_freq}
        
        # Sort by frequency and take top words
        sorted_words = sorted(filtered_words, key=lambda x: word_freq[x], reverse=True)
        if len(sorted_words) > self.max_vocab_size - 3:  # Reserve space for special tokens
            sorted_words = sorted_words[:self.max_vocab_size - 3]
        
        # Create vocabulary with special tokens
        vocab = ['<PAD>', '<UNK>', '<START>'] + sorted_words
        
        # Create mappings
        self.word_to_idx = {word: idx for idx, word in enumerate(vocab)}
        self.idx_to_word = {idx: word for word, idx in self.word_to_idx.items()}
        self.vocab = self.word_to_idx
        
        return len(vocab)
    
    def prepare_data(self, texts, labels, test_size=0.2, random_state=42):
        """Prepare data for training"""
        
        # Preprocess texts
        processed_texts = [self.preprocess_bangla_text(text) for text in texts]
        
        # Encode labels
        encoded_labels = self.label_encoder.fit_transform(labels)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            processed_texts, encoded_labels, test_size=test_size, 
            random_state=random_state, stratify=encoded_labels
        )
        
        # Build vocabulary on training data only
        vocab_size = self.build_vocab(X_train)
        
        return X_train, X_test, y_train, y_test, vocab_size