from .TN_CLASS_TCN import TN_CLASS_TCNModel


def create_model(model_name='TN_CLASS_TCN', **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name (default: 'TN_CLASS_TCN')
        **kwargs: Model parameters
    
    Returns:
        Model instance
    """
    if model_name == 'TN_CLASS_TCN':
        return TN_CLASS_TCNModel(**kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}")





