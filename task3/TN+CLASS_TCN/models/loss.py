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


class ClassificationLoss(nn.Module):
    """
    Classification Loss (Cross Entropy)
    """
    def __init__(self):
        super(ClassificationLoss, self).__init__()
        self.criterion = nn.CrossEntropyLoss()
    
    def forward(self, logits, labels):
        """
        Compute classification loss
        
        Parameters:
            logits: Classification logits, shape (batch, num_classes)
            labels: True labels, shape (batch,) or (batch, num_classes) - one-hot encoded
        
        Returns:
            Classification loss value
        """
        # Convert one-hot to class indices if needed
        if len(labels.shape) > 1:
            labels = torch.argmax(labels, dim=1)
        
        return self.criterion(logits, labels)


class CombinedLoss(nn.Module):
    """
    Combined Loss: Triplet Loss + Classification Loss
    L_total = λ_triplet * L_triplet + λ_class * L_class
    """
    def __init__(self, margin=0.5, lambda_triplet=1.0, lambda_class=1.0):
        """
        Parameters:
            margin: Margin for triplet loss (default: 0.5)
            lambda_triplet: Weight for triplet loss (default: 1.0)
            lambda_class: Weight for classification loss (default: 1.0)
        """
        super(CombinedLoss, self).__init__()
        self.triplet_loss = TripletLoss(margin=margin)
        self.class_loss = ClassificationLoss()
        self.lambda_triplet = lambda_triplet
        self.lambda_class = lambda_class
    
    def forward(self, f_anchor, f_positive, f_negative, logits_anchor, logits_positive, logits_negative, 
                labels_anchor, labels_positive, labels_negative):
        """
        Compute combined loss
        
        Parameters:
            f_anchor: Anchor feature vectors, shape (batch, embedding_dim)
            f_positive: Positive feature vectors, shape (batch, embedding_dim)
            f_negative: Negative feature vectors, shape (batch, embedding_dim)
            logits_anchor: Anchor classification logits, shape (batch, num_classes)
            logits_positive: Positive classification logits, shape (batch, num_classes)
            logits_negative: Negative classification logits, shape (batch, num_classes)
            labels_anchor: Anchor labels, shape (batch,) or (batch, num_classes)
            labels_positive: Positive labels, shape (batch,) or (batch, num_classes)
            labels_negative: Negative labels, shape (batch,) or (batch, num_classes)
        
        Returns:
            Dictionary with 'total', 'triplet', and 'class' losses
        """
        # Triplet loss
        triplet = self.triplet_loss(f_anchor, f_positive, f_negative)
        
        # Classification loss (average over anchor, positive, negative)
        class_anchor = self.class_loss(logits_anchor, labels_anchor)
        class_positive = self.class_loss(logits_positive, labels_positive)
        class_negative = self.class_loss(logits_negative, labels_negative)
        class_loss = (class_anchor + class_positive + class_negative) / 3.0
        
        # Combined loss
        total = self.lambda_triplet * triplet + self.lambda_class * class_loss
        
        return {
            'total': total,
            'triplet': triplet,
            'class': class_loss
        }





