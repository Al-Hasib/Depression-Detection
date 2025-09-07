import json

# Method 2: Using JSON (Human-readable, but only for string keys)
def save_vocab_json(vocab_to_idx, idx_to_vocab, vocab_size, save_path="vocab_data.json"):
    """Save vocabulary data using JSON"""
    vocab_data = {
        'vocab_to_idx': vocab_to_idx,
        'idx_to_vocab': {str(k): v for k, v in idx_to_vocab.items()},  # Convert int keys to strings
        'vocab_size': vocab_size
    }
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(vocab_data, f, ensure_ascii=False, indent=2)
    
    print(f"Vocabulary saved to {save_path}")

def load_vocab_json(load_path="vocab_data.json"):
    """Load vocabulary data using JSON"""
    try:
        with open(load_path, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)
        
        vocab_to_idx = vocab_data['vocab_to_idx']
        idx_to_vocab = {int(k): v for k, v in vocab_data['idx_to_vocab'].items()}  # Convert string keys back to int
        vocab_size = vocab_data['vocab_size']
        
        print(f"Vocabulary loaded from {load_path}")
        print(f"Vocab size: {vocab_size}")
        return vocab_to_idx, idx_to_vocab, vocab_size
    
    except FileNotFoundError:
        print(f"File {load_path} not found!")
        return None, None, None
    except Exception as e:
        print(f"Error loading vocabulary: {e}")
        return None, None, None