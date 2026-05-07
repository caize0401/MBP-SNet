from .TN_to_class import TN_to_classModel


def create_model(model_name='TN_to_class', **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name (default: 'TN_to_class')
        **kwargs: Model parameters
    
    Returns:
        Model instance
    """
    if model_name == 'TN_to_class':
        return TN_to_classModel(**kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}")





