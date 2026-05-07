from .lightgbm_model import LightGBMModel


def create_model(model_name='LightGBM', **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name (default: 'LightGBM')
        **kwargs: Model parameters
            - num_classes: Number of classes (default: 7)
            - Other LightGBM parameters
    
    Returns:
        Model instance
    """
    if model_name == 'LightGBM':
        return LightGBMModel(**kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}")
