import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):
    """
    Standard Triplet Loss
    L_triplet = E_(a,p,n)[max(0, ||f_a - f_p||_2 - ||f_a - f_n||_2 + m)]
    where f_a, f_p, f_n are feature vectors (embeddings)
    """
    def __init__(self, margin=0.5):
        """
        Parameters:
            margin: Margin parameter m (default: 0.5)
        """
        super(TripletLoss, self).__init__()
        self.margin = margin
    
    def forward(self, f_anchor, f_positive, f_negative):
        """
        Compute triplet loss
        
        Parameters:
            f_anchor: Anchor feature vectors, shape (batch, embedding_dim)
            f_positive: Positive feature vectors, shape (batch, embedding_dim)
            f_negative: Negative feature vectors, shape (batch, embedding_dim)
        
        Returns:
            Triplet loss value
        """
        # Compute L2 distances
        d_ap = F.pairwise_distance(f_anchor, f_positive, p=2)  # (batch,)
        d_an = F.pairwise_distance(f_anchor, f_negative, p=2)  # (batch,)
        
        # Triplet loss: max(0, d_ap - d_an + margin)
        loss = torch.clamp(d_ap - d_an + self.margin, min=0.0)
        
        return loss.mean()





