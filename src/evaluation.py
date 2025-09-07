import torch
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import torch.nn.functional as F


def evaluate_model(model, test_loader, label_encoder, device='cuda'):
    """Evaluate the model on test data"""
    from sklearn.metrics import precision_score, recall_score, f1_score
    
    model.eval()
    all_predictions = []
    all_labels = []
    all_probabilities = []
    
    with torch.no_grad():
        for texts, labels in test_loader:
            texts, labels = texts.to(device), labels.to(device)
            outputs = model(texts)
            probabilities = F.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    # Calculate comprehensive metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    
    # For binary classification
    if len(label_encoder.classes_) == 2:
        precision = precision_score(all_labels, all_predictions, average='binary')
        recall = recall_score(all_labels, all_predictions, average='binary')
        f1 = f1_score(all_labels, all_predictions, average='binary')
        
        # Also calculate for each class
        precision_per_class = precision_score(all_labels, all_predictions, average=None)
        recall_per_class = recall_score(all_labels, all_predictions, average=None)
        f1_per_class = f1_score(all_labels, all_predictions, average=None)
        
    else:
        # For multi-class classification
        precision = precision_score(all_labels, all_predictions, average='weighted')
        recall = recall_score(all_labels, all_predictions, average='weighted')
        f1 = f1_score(all_labels, all_predictions, average='weighted')
        
        # Per class metrics
        precision_per_class = precision_score(all_labels, all_predictions, average=None)
        recall_per_class = recall_score(all_labels, all_predictions, average=None)
        f1_per_class = f1_score(all_labels, all_predictions, average=None)
    
    # Classification report (detailed)
    class_names = label_encoder.classes_
    report = classification_report(
        all_labels, all_predictions, 
        target_names=class_names, 
        output_dict=True
    )
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    # Create comprehensive metrics dictionary
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'confusion_matrix': cm,
        'classification_report': report,
        'class_names': class_names
    }
    
    return metrics, all_predictions, all_labels, all_probabilities

def plot_training_history(history):
    """Plot training history"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    ax1.plot(history['train_losses'], label='Train Loss')
    ax1.plot(history['val_losses'], label='Validation Loss')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(history['train_accuracies'], label='Train Accuracy')
    ax2.plot(history['val_accuracies'], label='Validation Accuracy')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()

def print_evaluation_results(metrics):
    """Print detailed evaluation results"""
    
    print("=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    
    # Overall metrics
    print(f"Overall Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Overall Precision: {metrics['precision']:.4f}")
    print(f"Overall Recall: {metrics['recall']:.4f}")
    print(f"Overall F1-Score: {metrics['f1_score']:.4f}")
    
    print("\n" + "-" * 40)
    print("PER-CLASS METRICS")
    print("-" * 40)
    
    # Per-class metrics
    class_names = metrics['class_names']
    precision_per_class = metrics['precision_per_class']
    recall_per_class = metrics['recall_per_class']
    f1_per_class = metrics['f1_per_class']
    
    print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 55)
    
    for i, class_name in enumerate(class_names):
        print(f"{class_name:<15} {precision_per_class[i]:<12.4f} "
              f"{recall_per_class[i]:<12.4f} {f1_per_class[i]:<12.4f}")
    
    print("\n" + "-" * 40)
    print("DETAILED CLASSIFICATION REPORT")
    print("-" * 40)
    
    # Detailed report
    report = metrics['classification_report']
    for class_name in class_names:
        if class_name in report:
            class_metrics = report[class_name]
            print(f"\n{class_name}:")
            print(f"  Precision: {class_metrics['precision']:.4f}")
            print(f"  Recall: {class_metrics['recall']:.4f}")
            print(f"  F1-Score: {class_metrics['f1-score']:.4f}")
            print(f"  Support: {class_metrics['support']}")
    
    # Macro and weighted averages
    if 'macro avg' in report:
        macro = report['macro avg']
        weighted = report['weighted avg']
        
        print(f"\nMACRO AVERAGE:")
        print(f"  Precision: {macro['precision']:.4f}")
        print(f"  Recall: {macro['recall']:.4f}")
        print(f"  F1-Score: {macro['f1-score']:.4f}")
        
        print(f"\nWEIGHTED AVERAGE:")
        print(f"  Precision: {weighted['precision']:.4f}")
        print(f"  Recall: {weighted['recall']:.4f}")
        print(f"  F1-Score: {weighted['f1-score']:.4f}")
    
    print("=" * 60)
    """Plot confusion matrix"""
    cm = metrics['confusion_matrix']
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()

