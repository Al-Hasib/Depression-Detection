from bnlp import BengaliWord2Vec
import torch
import torch.nn as nn


class BengaliEmbeddingLayer(nn.Module):
    """
    Custom embedding layer using pre-trained Bengali Word2Vec with dimension adaptation
    """
    def __init__(self, vocab_to_idx, embedding_dim=300, freeze=False):
        super(BengaliEmbeddingLayer, self).__init__()
        
        # Load Bengali Word2Vec model
        self.bwv = BengaliWord2Vec()
        self.vocab_to_idx = vocab_to_idx
        self.target_embedding_dim = embedding_dim
        
        # Determine original Word2Vec dimension
        self.original_dim = self._get_word2vec_dimension()
        
        # Create embedding matrix
        embedding_matrix = self._create_embedding_matrix()
        
        # Create embedding layer with pre-trained weights
        self.embedding = nn.Embedding.from_pretrained(
            embedding_matrix, 
            freeze=freeze,
            padding_idx=0
        )
        
        # Add projection layer if dimensions don't match
        if self.original_dim != self.target_embedding_dim:
            self.projection = nn.Linear(self.original_dim, self.target_embedding_dim)
            print(f"Added projection layer: {self.original_dim} -> {self.target_embedding_dim}")
        else:
            self.projection = None
    
    def _get_word2vec_dimension(self):
        """Get the actual dimension of Bengali Word2Vec"""
        test_words = ['আমি', 'বাংলা', 'গ্রাম', 'মানুষ']
        
        for word in test_words:
            try:
                vector = self.bwv.get_word_vector(word)
                if vector is not None:
                    return vector.shape[0]
            except:
                continue
        
        print("Warning: Could not determine Word2Vec dimension, using 300")
        return 300
    
    def _create_embedding_matrix(self):
        """Create embedding matrix from Bengali Word2Vec"""
        vocab_size = len(self.vocab_to_idx)
        
        # Use original dimension for the embedding matrix
        embedding_dim = self.original_dim
        embedding_matrix = torch.zeros(vocab_size, embedding_dim)
        
        # Initialize with random values for unknown words
        nn.init.normal_(embedding_matrix, mean=0, std=0.1)
        
        # Fill with Word2Vec vectors where available
        found_count = 0
        for word, idx in self.vocab_to_idx.items():
            if word in ['<PAD>', '<UNK>']:
                continue
                
            try:
                # Get vector from Bengali Word2Vec
                vector = self.bwv.get_word_vector(word)
                if vector is not None:
                    vector_tensor = torch.tensor(vector, dtype=torch.float32)
                    
                    # Ensure vector has correct dimension
                    if vector_tensor.shape[0] == embedding_dim:
                        embedding_matrix[idx] = vector_tensor
                        found_count += 1
                    else:
                        # Handle dimension mismatch
                        if vector_tensor.shape[0] > embedding_dim:
                            embedding_matrix[idx] = vector_tensor[:embedding_dim]
                        else:
                            embedding_matrix[idx][:vector_tensor.shape[0]] = vector_tensor
                        found_count += 1
            except Exception as e:
                # Keep random initialization for words not in Word2Vec
                continue
        
        # Ensure padding token (index 0) is zero
        embedding_matrix[0] = torch.zeros(embedding_dim)
        
        print(f"Loaded {found_count}/{len(self.vocab_to_idx)-2} word vectors from Bengali Word2Vec")
        
        return embedding_matrix
    
    def forward(self, x):
        embedded = self.embedding(x)
        
        # Apply projection if needed
        if self.projection is not None:
            embedded = self.projection(embedded)
        
        return embedded