import torch
import numpy as np
from collections import defaultdict
from torch.utils.data import DataLoader
from tqdm import tqdm


def build_feature_library(model, train_dataset, device, num_classes=7):
    """
    Build feature library from training set
    
    For each class c, collect all feature vectors and compute the mean feature vector
    
    Parameters:
        model: Trained model
        train_dataset: Training dataset
        device: Device
        num_classes: Number of classes
    
    Returns:
        Dictionary: {class_idx: mean_feature_vector} where feature_vector shape is (embedding_dim,)
    """
    model.eval()
    feature_library = defaultdict(list)  # class_idx -> list of feature vectors
    
    print("Building feature library from training set...")
    
    # Collect all feature vectors from training set
    with torch.no_grad():
        dataloader = DataLoader(train_dataset, batch_size=32, shuffle=False, num_workers=4)
        for batch in tqdm(dataloader, desc='Collecting features'):
            features = batch['features'].to(device)
            type_indices = batch['type_idx'].numpy()
            
            # Get feature vectors: (batch, embedding_dim)
            # Try to get features with return_features=True, fallback to default if not supported
            try:
                feature_vectors, _ = model(features, return_features=True)
            except TypeError:
                # Model doesn't support return_features, use default forward
                feature_vectors = model(features)
            
            # Group by class
            for i, type_idx in enumerate(type_indices):
                feature_library[type_idx].append(feature_vectors[i].cpu().numpy())
    
    # Compute mean feature vector for each class
    mean_features = {}
    for class_idx in range(num_classes):
        if class_idx in feature_library and len(feature_library[class_idx]) > 0:
            # Stack all feature vectors: (N, embedding_dim)
            all_features = np.array(feature_library[class_idx])
            # Compute mean: (embedding_dim,)
            mean_features[class_idx] = torch.tensor(all_features.mean(axis=0), dtype=torch.float32)
        else:
            # No features for this class, create zero vector
            if len(feature_library) > 0:
                first_feat = list(feature_library.values())[0][0]
                embedding_dim = len(first_feat)
            else:
                embedding_dim = 128  # Default
            mean_features[class_idx] = torch.zeros(embedding_dim)
    
    print(f"Feature library built: {len(mean_features)} classes")
    return mean_features


def predict_with_features(model, features, feature_library, device, num_classes=7):
    """
    Predict class for samples using feature library
    
    Parameters:
        model: Trained model
        features: Input features, shape (trajectory_length, num_features) or (batch, trajectory_length, num_features)
        feature_library: Dictionary {class_idx: mean_feature_vector} where feature_vector shape is (embedding_dim,)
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
        # Get feature vectors: (batch, embedding_dim)
        # Try to get features with return_features=True, fallback to default if not supported
        try:
            feature_vectors, _ = model(features, return_features=True)
        except TypeError:
            # Model doesn't support return_features, use default forward
            feature_vectors = model(features)
        
        # Compute distances to each class
        distances = []
        for class_idx in range(num_classes):
            if class_idx in feature_library:
                class_feature = feature_library[class_idx].to(device)  # (embedding_dim,)
                
                # Compute L2 distance: ||f - f_c||_2
                # Expand class_feature: (embedding_dim,) -> (1, embedding_dim)
                class_feature_expanded = class_feature.unsqueeze(0)  # (1, embedding_dim)
                # Compute pairwise distance: (batch, embedding_dim) vs (1, embedding_dim) -> (batch,)
                batch_distances = torch.norm(feature_vectors - class_feature_expanded, p=2, dim=1)
                distances.append(batch_distances.cpu().numpy())
            else:
                # Class not in library, assign large distance
                distances.append(np.full(feature_vectors.shape[0], 1e10))
        
        # distances: list of arrays, each shape (batch_size,)
        distances = np.array(distances)  # (num_classes, batch_size)
        
        # Predict: arg min D(x, c)
        predictions = np.argmin(distances, axis=0)  # (batch_size,)
    
    if not is_batch:
        return predictions[0]
    return predictions

