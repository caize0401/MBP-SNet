import torch
import torch.nn as nn
import torch.nn.functional as F


def weighted_ordered_pair_distance(sample_prototypes, class_prototypes, weights):
    """
    Calculate weighted ordered pair distance between sample prototypes and class prototypes
    
    Ordered pair matching strategy with soft weights:
    - Match P_s_1 with P_c_1, P_s_2 with P_c_2, ..., P_s_K with P_c_K (one-to-one matching)
    - Calculate distance for each pair: d_i = ||P_s_i - P_c_i||
    - Multiply each distance by soft weight w_i
    - Return weighted average: Σ(w_i * d_i) / Σ(w_i)
    
    Parameters:
        sample_prototypes: Sample prototypes, shape (K, D) or (batch, K, D)
        class_prototypes: Class prototypes, shape (K, D)
        weights: Soft weights, shape (K,) or (batch, K)
    
    Returns:
        Weighted average distance: scalar or (batch,)
    """
    if len(sample_prototypes.shape) == 2:
        # Single sample case: (K, D)
        K = sample_prototypes.shape[0]
        
        # Calculate distance for each ordered pair
        pair_distances = []
        for i in range(K):
            p_s_i = sample_prototypes[i]  # (D,)
            p_c_i = class_prototypes[i]    # (D,)
            # Compute L2 distance for this pair
            dist = torch.norm(p_s_i - p_c_i, p=2)
            pair_distances.append(dist)
        
        # Stack distances: (K,)
        distances = torch.stack(pair_distances)
        
        # Apply soft weights and compute weighted average
        weighted_dist = torch.sum(weights * distances) / (torch.sum(weights) + 1e-8)
        
        return weighted_dist
    else:
        # Batch case: (batch, K, D)
        batch_size = sample_prototypes.shape[0]
        weighted_distances = []
        for b in range(batch_size):
            dist = weighted_ordered_pair_distance(
                sample_prototypes[b], 
                class_prototypes, 
                weights[b]
            )
            weighted_distances.append(dist)
        return torch.stack(weighted_distances)


class MetricLoss(nn.Module):
    """
    Metric Learning Loss based on Weighted Ordered Pair Distance
    L_metric = max(0, d(X, y) - d(X, c) + β)
    where:
    - d(X, y) is the weighted ordered pair distance between sample X and its true class y
    - d(X, c) is the weighted ordered pair distance between sample X and a different class c (c ≠ y)
    - β is the margin parameter (default: 0.5)
    """
    def __init__(self, beta=0.5):
        """
        Parameters:
            beta: Margin parameter β (default: 0.5)
        """
        super(MetricLoss, self).__init__()
        self.beta = beta
    
    def forward(self, sample_prototypes, weights, true_class_indices, class_prototypes):
        """
        Compute metric loss
        
        Parameters:
            sample_prototypes: Sample prototypes, shape (batch, K, D)
            weights: Soft weights, shape (batch, K)
            true_class_indices: True class indices, shape (batch,) - class indices (0-6)
            class_prototypes: Class prototypes table, shape (num_classes, K, D)
        
        Returns:
            Metric loss value
        """
        batch_size = sample_prototypes.shape[0]
        num_classes = class_prototypes.shape[0]
        
        losses = []
        
        for i in range(batch_size):
            sample_proto = sample_prototypes[i]  # (K, D)
            sample_weights = weights[i]  # (K,)
            
            # Convert to int if tensor, otherwise use directly
            if isinstance(true_class_indices[i], torch.Tensor):
                true_class = true_class_indices[i].item()
            else:
                true_class = int(true_class_indices[i])
            
            # Get true class prototypes: (K, D)
            true_class_proto = class_prototypes[true_class]
            
            # Calculate d(X, y): Weighted ordered pair distance to true class
            d_true = weighted_ordered_pair_distance(sample_proto, true_class_proto, sample_weights)
            
            # Randomly select a different class c ≠ y
            other_classes = [c for c in range(num_classes) if c != true_class]
            if len(other_classes) == 0:
                # Only one class, skip
                continue
            
            # Randomly select one different class using torch (for GPU compatibility)
            # Randomly select one index
            rand_idx = torch.randint(0, len(other_classes), (1,), device=sample_prototypes.device).item()
            different_class = other_classes[rand_idx]
            different_class_proto = class_prototypes[different_class]  # (K, D)
            
            # Calculate d(X, c): Weighted ordered pair distance to different class
            d_diff = weighted_ordered_pair_distance(sample_proto, different_class_proto, sample_weights)
            
            # Metric loss: max(0, d(X, y) - d(X, c) + β)
            loss = torch.clamp(d_true - d_diff + self.beta, min=0.0)
            losses.append(loss)
        
        if len(losses) == 0:
            return torch.tensor(0.0, device=sample_prototypes.device, requires_grad=True)
        
        return torch.stack(losses).mean()


class CoverLoss(nn.Module):
    """
    Prototype Coverage Loss to encourage diversity within class prototypes
    L_cover = 1/(K(K-1)) ∑_(p≠q) max(0, cos(p_c^(p), p_c^(q)) - δ)
    
    This loss encourages class behavior prototypes within the same class to be diverse,
    preventing prototype collapse.
    
    Parameters:
        δ: Similarity threshold (default: 0.5)
    """
    def __init__(self, delta=0.5):
        """
        Parameters:
            delta: Similarity threshold δ (default: 0.5)
        """
        super(CoverLoss, self).__init__()
        self.delta = delta
    
    def forward(self, class_prototypes):
        """
        Compute cover loss for all classes
        
        Parameters:
            class_prototypes: Class prototypes table, shape (num_classes, K, D)
        
        Returns:
            Cover loss value
        """
        num_classes = class_prototypes.shape[0]
        K = class_prototypes.shape[1]
        
        total_loss = 0.0
        num_pairs = 0
        
        # For each class
        for c in range(num_classes):
            class_proto = class_prototypes[c]  # (K, D)
            
            # Compute cosine similarity between all pairs of prototypes within this class
            # Normalize prototypes for cosine similarity
            class_proto_norm = F.normalize(class_proto, p=2, dim=1)  # (K, D)
            
            # Compute pairwise cosine similarities: (K, K)
            # cosine_sim[i, j] = dot(class_proto_norm[i], class_proto_norm[j])
            cosine_sim = torch.mm(class_proto_norm, class_proto_norm.t())  # (K, K)
            
            # For each pair (p, q) where p ≠ q
            for p in range(K):
                for q in range(K):
                    if p != q:
                        cos_val = cosine_sim[p, q]
                        # max(0, cos(p_c^(p), p_c^(q)) - δ)
                        loss_pair = torch.clamp(cos_val - self.delta, min=0.0)
                        total_loss += loss_pair
                        num_pairs += 1
        
        # Normalize by K(K-1) * num_classes
        # Note: Each class has K(K-1) pairs, so total pairs = num_classes * K(K-1)
        if num_pairs > 0:
            # Average over all pairs
            loss = total_loss / num_pairs
        else:
            loss = torch.tensor(0.0, device=class_prototypes.device, requires_grad=True)
        
        return loss


class TotalLoss(nn.Module):
    """
    Total loss combining Metric Loss and Cover Loss
    L_total = L_metric + λ * L_cover
    """
    def __init__(self, beta=0.5, lambda_cover=0.1, delta=0.5):
        """
        Parameters:
            beta: Margin for metric loss (default: 0.5)
            lambda_cover: Weight for cover loss λ (default: 0.1)
            delta: Similarity threshold for cover loss (default: 0.5)
        """
        super(TotalLoss, self).__init__()
        self.metric_loss = MetricLoss(beta=beta)
        self.cover_loss = CoverLoss(delta=delta)
        self.lambda_cover = lambda_cover
    
    def forward(self, sample_prototypes, weights, true_class_indices, class_prototypes):
        """
        Compute total loss
        
        Parameters:
            sample_prototypes: Sample prototypes, shape (batch, K, D)
            weights: Soft weights, shape (batch, K)
            true_class_indices: True class indices, shape (batch,) or (batch, num_classes)
            class_prototypes: Class prototypes table, shape (num_classes, K, D)
        
        Returns:
            Dictionary with 'total', 'metric', and 'cover' losses
        """
        # Convert labels to class indices if needed
        if len(true_class_indices.shape) > 1:
            # One-hot encoded, convert to indices
            true_class_indices = torch.argmax(true_class_indices, dim=1)
        
        # Metric loss
        metric = self.metric_loss(sample_prototypes, weights, true_class_indices, class_prototypes)
        
        # Cover loss
        cover = self.cover_loss(class_prototypes)
        
        # Total loss
        total = metric + self.lambda_cover * cover
        
        return {
            'total': total,
            'metric': metric,
            'cover': cover
        }


