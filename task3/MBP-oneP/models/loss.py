import torch
import torch.nn as nn
import torch.nn.functional as F


def prototype_distance(sample_prototype, class_prototype):
    """
    Calculate L2 distance between sample prototype and class prototype
    
    Parameters:
        sample_prototype: Sample prototype, shape (D,) or (batch, D)
        class_prototype: Class prototype, shape (D,)
    
    Returns:
        Distance: scalar or (batch,)
    """
    if len(sample_prototype.shape) == 1:
        # Single sample case: (D,)
        dist = torch.norm(sample_prototype - class_prototype, p=2)
        return dist
    else:
        # Batch case: (batch, D)
        # Compute distance for each sample in batch
        # sample_prototype: (batch, D), class_prototype: (D,)
        # Expand class_prototype: (D,) -> (batch, D)
        class_prototype_expanded = class_prototype.unsqueeze(0).expand(sample_prototype.shape[0], -1)
        # Compute L2 distance: (batch, D) -> (batch,)
        dist = torch.norm(sample_prototype - class_prototype_expanded, p=2, dim=1)
        return dist


class MetricLoss(nn.Module):
    """
    Metric Learning Loss based on direct prototype distance
    L_metric = max(0, d(X, y) - d(X, c) + β)
    where:
    - d(X, y) is the L2 distance between sample X's prototype and its true class y's prototype
    - d(X, c) is the L2 distance between sample X's prototype and a different class c's prototype (c ≠ y)
    - β is the margin parameter (default: 0.5)
    """
    def __init__(self, beta=0.5):
        """
        Parameters:
            beta: Margin parameter β (default: 0.5)
        """
        super(MetricLoss, self).__init__()
        self.beta = beta
    
    def forward(self, sample_prototypes, true_class_indices, class_prototypes):
        """
        Compute metric loss
        
        Parameters:
            sample_prototypes: Sample prototypes, shape (batch, D)
            true_class_indices: True class indices, shape (batch,) - class indices (0-6)
            class_prototypes: Class prototypes table, shape (num_classes, D)
        
        Returns:
            Metric loss value
        """
        batch_size = sample_prototypes.shape[0]
        num_classes = class_prototypes.shape[0]
        
        losses = []
        
        for i in range(batch_size):
            sample_proto = sample_prototypes[i]  # (D,)
            # Convert to int if tensor, otherwise use directly
            if isinstance(true_class_indices[i], torch.Tensor):
                true_class = true_class_indices[i].item()
            else:
                true_class = int(true_class_indices[i])
            
            # Get true class prototype: (D,)
            true_class_proto = class_prototypes[true_class]
            
            # Calculate d(X, y): L2 distance to true class
            d_true = prototype_distance(sample_proto, true_class_proto)
            
            # Randomly select a different class c ≠ y
            other_classes = [c for c in range(num_classes) if c != true_class]
            if len(other_classes) == 0:
                # Only one class, skip
                continue
            
            # Randomly select one different class using torch (for GPU compatibility)
            # Randomly select one index
            rand_idx = torch.randint(0, len(other_classes), (1,), device=sample_prototypes.device).item()
            different_class = other_classes[rand_idx]
            different_class_proto = class_prototypes[different_class]  # (D,)
            
            # Calculate d(X, c): L2 distance to different class
            d_diff = prototype_distance(sample_proto, different_class_proto)
            
            # Metric loss: max(0, d(X, y) - d(X, c) + β)
            loss = torch.clamp(d_true - d_diff + self.beta, min=0.0)
            losses.append(loss)
        
        if len(losses) == 0:
            return torch.tensor(0.0, device=sample_prototypes.device, requires_grad=True)
        
        return torch.stack(losses).mean()


class CoverLoss(nn.Module):
    """
    Prototype Coverage Loss to encourage diversity between different class prototypes
    Since each class has only one prototype, we encourage inter-class diversity instead.
    L_cover = 1/(C(C-1)) ∑_(c1≠c2) max(0, δ - cos(p_c1, p_c2))
    
    This loss encourages class behavior prototypes from different classes to be diverse,
    preventing class prototypes from collapsing to similar representations.
    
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
            class_prototypes: Class prototypes table, shape (num_classes, D)
        
        Returns:
            Cover loss value
        """
        num_classes = class_prototypes.shape[0]
        
        # Normalize prototypes for cosine similarity
        class_proto_norm = F.normalize(class_prototypes, p=2, dim=1)  # (num_classes, D)
        
        # Compute pairwise cosine similarities: (num_classes, num_classes)
        cosine_sim = torch.mm(class_proto_norm, class_proto_norm.t())  # (num_classes, num_classes)
        
        total_loss = 0.0
        num_pairs = 0
        
        # For each pair of different classes
        for c1 in range(num_classes):
            for c2 in range(num_classes):
                if c1 != c2:
                    cos_val = cosine_sim[c1, c2]
                    # max(0, δ - cos(p_c1, p_c2)): penalize high similarity
                    loss_pair = torch.clamp(self.delta - cos_val, min=0.0)
                    total_loss += loss_pair
                    num_pairs += 1
        
        # Normalize by num_pairs
        if num_pairs > 0:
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
    
    def forward(self, sample_prototypes, true_class_indices, class_prototypes):
        """
        Compute total loss
        
        Parameters:
            sample_prototypes: Sample prototypes, shape (batch, D)
            true_class_indices: True class indices, shape (batch,) or (batch, num_classes)
            class_prototypes: Class prototypes table, shape (num_classes, D)
        
        Returns:
            Dictionary with 'total', 'metric', and 'cover' losses
        """
        # Convert labels to class indices if needed
        if len(true_class_indices.shape) > 1:
            # One-hot encoded, convert to indices
            true_class_indices = torch.argmax(true_class_indices, dim=1)
        
        # Metric loss
        metric = self.metric_loss(sample_prototypes, true_class_indices, class_prototypes)
        
        # Cover loss
        cover = self.cover_loss(class_prototypes)
        
        # Total loss
        total = metric + self.lambda_cover * cover
        
        return {
            'total': total,
            'metric': metric,
            'cover': cover
        }


