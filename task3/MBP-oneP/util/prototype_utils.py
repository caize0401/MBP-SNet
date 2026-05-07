import torch
import numpy as np
from models.loss import prototype_distance


def predict_with_class_prototypes(model, features, device, num_classes=7):
    """
    Predict class for samples using class prototypes table
    
    Uses direct L2 distance: for each sample, compute L2 distance to each class prototype,
    then predict the class with minimum distance.
    
    Parameters:
        model: Trained model with class_prototypes
        features: Input features, shape (trajectory_length, num_features) or (batch, trajectory_length, num_features)
        device: Device
        num_classes: Number of classes
    
    Returns:
        Predicted class index (or array of indices if batch)
    """
    model.eval()
    
    is_batch = len(features.shape) == 3
    if not is_batch:
        features = features.unsqueeze(0)
    
    features = features.to(device)
    
    with torch.no_grad():
        # Get sample prototypes: (batch, D)
        sample_prototypes = model(features)
        
        # Get class prototypes table: (num_classes, D)
        class_prototypes = model.get_class_prototypes()
        
        # Compute L2 distances to each class
        distances = []
        for class_idx in range(num_classes):
            class_proto = class_prototypes[class_idx]  # (D,)
            
            # Compute L2 distance for each sample in batch
            batch_distances = prototype_distance(sample_prototypes, class_proto)  # (batch,)
            distances.append(batch_distances.cpu().numpy())
        
        # distances: list of arrays, shape (num_classes, batch_size)
        distances = np.array(distances)  # (num_classes, batch_size)
        
        # Predict: arg min d(X, c)
        predictions = np.argmin(distances, axis=0)  # (batch_size,)
    
    if not is_batch:
        return predictions[0]
    return predictions


