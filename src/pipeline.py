from src.processor import BanglaTextProcessor
from src.dataset import BanglaTextDataset
from torch.utils.data import DataLoader
import pandas as pd
import torch
from src.train import train_model
from src.evaluation import evaluate_model, print_evaluation_results

df = pd.read_excel("BSMDD_v3_textcleaned - 21K.xlsx") 

def pipeline(model, num_epochs=10, max_length=256, max_vocab_size=30000, lr=0.001, batch_size=32):

    processor = BanglaTextProcessor(min_freq=1, max_vocab_size=max_vocab_size)
    X_train, X_test, y_train, y_test, vocab_size = processor.prepare_data(df['text'], df['label'], test_size=0.2, random_state=42)
    
    train_dataset = BanglaTextDataset(X_train, y_train, processor.vocab, max_length)
    test_dataset = BanglaTextDataset(X_test, y_test, processor.vocab, max_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    num_classes = len(processor.label_encoder.classes_)

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Train model
    print("Training model...")
    history = train_model(model, train_loader, test_loader, num_epochs=num_epochs, device=device, lr=lr)
    print("Evaluating model...")
    metrics, predictions, true_labels, probabilities = evaluate_model(
            model, test_loader, processor.label_encoder, device
        )
    print_evaluation_results(metrics)
    return history