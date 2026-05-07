from .TN_TCN import TN_TCNModel


def create_model(model_name='TN_TCN', **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name (default: 'TN_TCN')
        **kwargs: Model parameters
    
    Returns:
        Model instance
    """
    if model_name == 'TN_TCN':
        return TN_TCNModel(**kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}")





