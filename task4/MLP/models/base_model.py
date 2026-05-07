from .MLP import MLPModel


def create_model(model_name='MLP', **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name (default: 'MLP')
        **kwargs: Model parameters
            - input_dim: Input dimension (default: 20)
            - num_classes: Number of classes (default: 7)
            - hidden_dims: List of hidden layer dimensions (default: [128, 256, 128])
            - dropout: Dropout rate (default: 0.3)
    
    Returns:
        Model instance
    """
    if model_name == 'MLP':
        return MLPModel(**kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}")



