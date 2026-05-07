from .TCN_multi_scale import TCNMultiScaleModel


def create_model(model_name='TCN_multi_scale', **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name (default: 'TCN_multi_scale')
        **kwargs: Model parameters
    
    Returns:
        Model instance
    """
    if model_name == 'TCN_multi_scale':
        return TCNMultiScaleModel(**kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}")





