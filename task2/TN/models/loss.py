import torch
import torch.nn as nn
import torch.nn.functional as F


def min_prototype_distance(z_a, z_p):
    """
    Calculate minimum prototype distance between two sets of prototypes
    
    Parameters:
        z_a: Prototypes from anchor sample, shape (K, D) or (batch, K, D)
        z_p: Prototypes from positive/negative sample, shape (K, D) or (batch, K, D)
    
    Returns:
        Minimum distance: min ||z_a_i - z_p_j||_2 over all i, j
    """
    if len(z_a.shape) == 2:
        # Single sample case: (K, D)
        # Compute pairwise distances: (K, D) vs (K, D) -> (K, K)
        # z_a: (K, D), z_p: (K, D)
        # Expand: z_a: (K, 1, D), z_p: (1, K, D)
        z_a_expanded = z_a.unsqueeze(1)  # (K, 1, D)
        z_p_expanded = z_p.unsqueeze(0)  # (1, K, D)
        # Compute L2 distance: (K, K)
        distances = torch.norm(z_a_expanded - z_p_expanded, p=2, dim=2)
        # Return minimum distance
        return distances.min()
    else:
        # Batch case: (batch, K, D)
        batch_size = z_a.shape[0]
        min_distances = []
        for i in range(batch_size):
            dist = min_prototype_distance(z_a[i], z_p[i])
            min_distances.append(dist)
        return torch.stack(min_distances)


class TripletLoss(nn.Module):
    """
    Prototype-aware Triplet Loss
    L_triplet = E_(a,p,n)[max(0, d(z_a, z_p) - d(z_a, z_n) + m)]
    where d(z_a, z_p) = min ||z_a_i - z_p_j||_2 over all i, j
    """
    def __init__(self, margin=0.5):
        """
        Parameters:
            margin: Margin parameter m (default: 0.5)
        """
        super(TripletLoss, self).__init__()
        self.margin = margin
    
    def forward(self, z_anchor, z_positive, z_negative):
        """
        Compute triplet loss
        
        Parameters:
            z_anchor: Anchor prototypes, shape (batch, K, D)
            z_positive: Positive prototypes, shape (batch, K, D)
            z_negative: Negative prototypes, shape (batch, K, D)
        
        Returns:
            Triplet loss value
        """
        batch_size = z_anchor.shape[0]
        
        # Compute minimum prototype distances for each sample in batch
        d_ap = []  # distances between anchor and positive
        d_an = []  # distances between anchor and negative
        
        for i in range(batch_size):
            # Compute min distance: d(z_a, z_p) = min ||z_a_i - z_p_j||_2
            d_ap_i = min_prototype_distance(z_anchor[i], z_positive[i])
            d_an_i = min_prototype_distance(z_anchor[i], z_negative[i])
            d_ap.append(d_ap_i)
            d_an.append(d_an_i)
        
        d_ap = torch.stack(d_ap)  # (batch,)
        d_an = torch.stack(d_an)  # (batch,)
        
        # Triplet loss: max(0, d_ap - d_an + margin)
        loss = torch.clamp(d_ap - d_an + self.margin, min=0.0)
        
        return loss.mean()


class InterClassRegularization(nn.Module):
    """
    Inter-class separation regularization
    L_inter = (1/(C(C-1))) * Σ max(0, δ - ||C_c - C_c'||_2)
    where C_c is the class center (mean of all prototypes for class c)
    """
    def __init__(self, delta=1.0):
        """
        Parameters:
            delta: Margin parameter δ (default: 1.0)
        """
        super(InterClassRegularization, self).__init__()
        self.delta = delta
    
    def forward(self, prototypes, labels, num_classes=7):
        """
        Compute inter-class regularization
        
        Parameters:
            prototypes: All prototypes in batch, shape (batch, K, D)
            labels: Class labels, shape (batch,) - class indices (0-6)
            num_classes: Number of classes (default: 7)
        
        Returns:
            Inter-class regularization loss
        """
        # Convert labels to class indices if needed
        if len(labels.shape) > 1:
            # One-hot encoded, convert to indices
            labels = torch.argmax(labels, dim=1)
        
        # Group prototypes by class
        # For each class c, collect all prototypes: Z_c = {z_c,i,k | i=1..N_c, k=1..K}
        class_prototypes = {}  # class_idx -> list of prototype tensors
        
        batch_size = prototypes.shape[0]
        num_prototypes = prototypes.shape[1]
        
        for i in range(batch_size):
            class_idx = labels[i].item()
            if class_idx not in class_prototypes:
                class_prototypes[class_idx] = []
            # Add all K prototypes for this sample
            for k in range(num_prototypes):
                class_prototypes[class_idx].append(prototypes[i, k])
        
        # Compute class centers: C_c = (1/|Z_c|) * Σ z (z ∈ Z_c)
        class_centers = {}
        for class_idx, proto_list in class_prototypes.items():
            if len(proto_list) > 0:
                # Stack all prototypes: (|Z_c|, D)
                proto_tensor = torch.stack(proto_list)
                # Compute mean: (D,)
                class_centers[class_idx] = proto_tensor.mean(dim=0)
        
        # Compute inter-class separation loss
        # L_inter = (1/(C(C-1))) * Σ max(0, δ - ||C_c - C_c'||_2)
        if len(class_centers) < 2:
            # Need at least 2 classes to compute inter-class loss
            return torch.tensor(0.0, device=prototypes.device, requires_grad=True)
        
        class_indices = sorted(class_centers.keys())
        num_pairs = 0
        total_loss = 0.0
        
        for i, c_i in enumerate(class_indices):
            for j, c_j in enumerate(class_indices):
                if i < j:  # Avoid duplicate pairs
                    center_i = class_centers[c_i]
                    center_j = class_centers[c_j]
                    # Compute L2 distance
                    dist = torch.norm(center_i - center_j, p=2)
                    # max(0, δ - dist)
                    loss_pair = torch.clamp(self.delta - dist, min=0.0)
                    total_loss += loss_pair
                    num_pairs += 1
        
        if num_pairs > 0:
            # Normalize by number of pairs
            loss = total_loss / num_pairs
        else:
            loss = torch.tensor(0.0, device=prototypes.device, requires_grad=True)
        
        return loss


class TotalLoss(nn.Module):
    """
    Total loss combining Triplet Loss and Inter-class Regularization
    L_total = L_triplet + λ * L_inter
    """
    def __init__(self, margin=0.5, lambda_reg=0.0, delta=1.0):
        """
        Parameters:
            margin: Margin for triplet loss (default: 0.5)
            lambda_reg: Weight for inter-class regularization λ (default: 0.0, i.e., no regularization)
            delta: Margin for inter-class regularization (default: 1.0)
        """
        super(TotalLoss, self).__init__()
        self.triplet_loss = TripletLoss(margin=margin)
        self.inter_reg = InterClassRegularization(delta=delta)
        self.lambda_reg = lambda_reg
    
    def forward(self, z_anchor, z_positive, z_negative, z_all=None, labels_all=None):
        """
        Compute total loss
        
        Parameters:
            z_anchor: Anchor prototypes, shape (batch, K, D)
            z_positive: Positive prototypes, shape (batch, K, D)
            z_negative: Negative prototypes, shape (batch, K, D)
            z_all: All prototypes in batch (for inter-class reg), shape (batch, K, D)
            labels_all: All labels in batch (for inter-class reg), shape (batch,) or (batch, num_classes)
        
        Returns:
            Dictionary with 'total', 'triplet', and 'inter' losses
        """
        # Triplet loss
        triplet = self.triplet_loss(z_anchor, z_positive, z_negative)
        
        # Inter-class regularization (if lambda_reg > 0)
        if self.lambda_reg > 0 and z_all is not None and labels_all is not None:
            inter = self.inter_reg(z_all, labels_all)
            total = triplet + self.lambda_reg * inter
        else:
            inter = torch.tensor(0.0, device=triplet.device)
            total = triplet
        
        return {
            'total': total,
            'triplet': triplet,
            'inter': inter
        }







