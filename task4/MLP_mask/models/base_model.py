from .MLP import MaskedMLPModel


def create_model(model_name='MLP_mask', **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name (default: 'MLP_mask')
        **kwargs: Model parameters
            - feat_dim: Feature dimension (default: 10)
            - num_classes: Number of classes (default: 7)
            - hidden_dims: List of hidden layer dimensions (default: [128, 256, 128])
            - dropout: Dropout rate (default: 0.3)
    
    Returns:
        Model instance
    """
    if model_name == 'MLP_mask':
        return MaskedMLPModel(**kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}")
