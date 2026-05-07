import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def calculate_metrics(y_true, y_pred, num_classes=7):
    """
    Calculate accuracy, precision, recall, and F1 score
    
    Parameters:
        y_true: True labels (class indices)
        y_pred: Predicted labels (class indices or probabilities)
        num_classes: Number of classes
    
    Returns:
        Dictionary with metrics
    """
    # Convert to numpy if needed
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Convert probabilities to class indices if needed
    if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
        y_pred = np.argmax(y_pred, axis=1)
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'support': support
    }








