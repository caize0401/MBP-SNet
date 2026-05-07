import torch
import numpy as np
from sklearn.cluster import KMeans
from collections import defaultdict
from torch.utils.data import DataLoader
from tqdm import tqdm


def build_prototype_library(model, train_dataset, device, num_prototypes=4, num_classes=7):
    """
    Build prototype library from training set
    
    For each class c, collect all prototypes, then use KMeans (k=K) to get K class behavior prototypes
    
    Parameters:
        model: Trained model
        train_dataset: Training dataset
        device: Device
        num_prototypes: Number of prototypes K
        num_classes: Number of classes
    
    Returns:
        Dictionary: {class_idx: prototypes} where prototypes shape is (K, D)
    """
    model.eval()
    prototype_library = defaultdict(list)  # class_idx -> list of prototype tensors
    
    print("Building prototype library from training set...")
    
    # Collect all prototypes from training set
    with torch.no_grad():
        dataloader = DataLoader(train_dataset, batch_size=32, shuffle=False, num_workers=4)
        for batch in tqdm(dataloader, desc='Collecting prototypes'):
            features = batch['features'].to(device)
            type_indices = batch['type_idx'].numpy()
            
            # Get prototypes: (batch, K, D)
            prototypes = model(features)
            
            # Group by class
            for i, type_idx in enumerate(type_indices):
                # Add all K prototypes for this sample
                for k in range(num_prototypes):
                    prototype_library[type_idx].append(prototypes[i, k].cpu().numpy())
    
    # Aggregate prototypes using KMeans for each class
    aggregated_prototypes = {}
    for class_idx in range(num_classes):
        if class_idx in prototype_library and len(prototype_library[class_idx]) > 0:
            # Stack all prototypes: (N, D) where N is total number of prototypes
            all_prototypes = np.array(prototype_library[class_idx])
            
            if len(all_prototypes) >= num_prototypes:
                # Use KMeans to get K class behavior prototypes
                kmeans = KMeans(n_clusters=num_prototypes, random_state=42, n_init=10)
                kmeans.fit(all_prototypes)
                # Get cluster centers: (K, D)
                aggregated_prototypes[class_idx] = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32)
            else:
                # Not enough prototypes, use all available
                aggregated_prototypes[class_idx] = torch.tensor(all_prototypes, dtype=torch.float32)
        else:
            # No prototypes for this class, create zero prototypes
            # Use prototype_dim from first sample's prototype dimension
            if len(prototype_library) > 0:
                first_proto = list(prototype_library.values())[0][0]
                prototype_dim = len(first_proto)
            else:
                prototype_dim = 128  # Default
            aggregated_prototypes[class_idx] = torch.zeros(num_prototypes, prototype_dim)
    
    print(f"Prototype library built: {len(aggregated_prototypes)} classes")
    return aggregated_prototypes


def predict_with_prototypes(model, features, prototype_library, device, num_prototypes=4, num_classes=7):
    """
    Predict class for a single sample using prototype library
    
    Parameters:
        model: Trained model
        features: Input features, shape (trajectory_length, num_features) or (batch, trajectory_length, num_features)
        prototype_library: Dictionary {class_idx: prototypes} where prototypes shape is (K, D)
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
        # Get prototypes: (batch, K, D)
        prototypes = model(features)
        
        # Compute distances to each class
        distances = []
        for class_idx in range(num_classes):
            if class_idx in prototype_library:
                class_prototypes = prototype_library[class_idx].to(device)  # (K, D)
                
                # Compute minimum distance: min ||z_i - p_c,j||_2 over all i, j
                batch_distances = []
                for b in range(prototypes.shape[0]):
                    sample_prototypes = prototypes[b]  # (K, D)
                    # Compute pairwise distances: (K, K)
                    sample_expanded = sample_prototypes.unsqueeze(1)  # (K, 1, D)
                    class_expanded = class_prototypes.unsqueeze(0)  # (1, K, D)
                    pairwise_dist = torch.norm(sample_expanded - class_expanded, p=2, dim=2)  # (K, K)
                    min_dist = pairwise_dist.min()
                    batch_distances.append(min_dist.item())
                
                distances.append(batch_distances)
            else:
                # Class not in library, assign large distance
                distances.append([1e10] * prototypes.shape[0])
        
        # distances: list of lists, shape (num_classes, batch_size)
        distances = np.array(distances)  # (num_classes, batch_size)
        
        # Predict: arg min D(x, c)
        predictions = np.argmin(distances, axis=0)  # (batch_size,)
    
    if not is_batch:
        return predictions[0]
    return predictions







