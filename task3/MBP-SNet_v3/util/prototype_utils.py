import torch
import numpy as np
from models.loss import ordered_pair_distance


def predict_with_class_prototypes(model, features, device, num_prototypes=4, num_classes=7):
    """
    Predict class for samples using class prototypes table
    
    Uses Ordered Pair Distance: for each sample, compute minimum ordered pair distance to each class,
    then predict the class with minimum distance.
    
    Ordered pair matching: P_s_1 matches P_c_1, P_s_2 matches P_c_2, ..., P_s_K matches P_c_K
    Then find the minimum distance among all pairs for each class.
    
    Parameters:
        model: Trained model with class_prototypes
        features: Input features, shape (trajectory_length, num_features) or (batch, trajectory_length, num_features)
        device: Device
        num_prototypes: Number of prototypes K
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
        # Get sample prototypes: (batch, K, D)
        sample_prototypes = model(features)
        
        # Get class prototypes table: (num_classes, K, D)
        class_prototypes = model.get_class_prototypes()
        
        # Compute minimum ordered pair distances to each class
        distances = []
        for class_idx in range(num_classes):
            class_proto = class_prototypes[class_idx]  # (K, D)
            
            # Compute minimum ordered pair distance for each sample in batch
            batch_distances = []
            for b in range(sample_prototypes.shape[0]):
                sample_proto = sample_prototypes[b]  # (K, D)
                # Compute minimum ordered pair distance
                min_pair_dist = ordered_pair_distance(sample_proto, class_proto)
                batch_distances.append(min_pair_dist.item())
            
            distances.append(batch_distances)
        
        # distances: list of lists, shape (num_classes, batch_size)
        distances = np.array(distances)  # (num_classes, batch_size)
        
        # Predict: arg min d(X, c)
        predictions = np.argmin(distances, axis=0)  # (batch_size,)
    
    if not is_batch:
        return predictions[0]
    return predictions


