"""
Interpretability module for EEG-BCI Assistive package.

Provides tools for understanding and explaining model predictions in EEG-based
brain-computer interfaces. This module implements multiple explanation methods
to help clinicians and researchers trust and validate model decisions.

Available Explanation Methods:
- SHAP (SHapley Additive exPlanations): Game-theoretic feature importance
- Integrated Gradients: Deep learning attribution for neural networks
- LIME (Local Interpretable Model-agnostic Explanations): Local explanations
- Attention Visualization: For models with built-in attention mechanisms
- Topographic Mapping: Spatial visualization of brain activity

Example:
    >>> from eeg_bci_assistive.interpretability import EEGModelExplainer
    >>> 
    >>> # Initialize explainer with trained model
    >>> explainer = EEGModelExplainer(model, n_channels=14, n_samples=128)
    >>> 
    >>> # Generate comprehensive explanation report
    >>> report = explainer.generate_full_report(eeg_sample, background_data)
    >>> 
    >>> # Access specific explanations
    >>> top_channels = report['summary']['top_channels']
    >>> print(f"Most important channels: {top_channels}")
"""

# Main explainer class
from .explainer import EEGModelExplainer

# Visualization utilities
from .visualization import (
    plot_channel_importance,
    plot_temporal_attention,
    plot_confusion_matrix,
    plot_training_history,
    plot_topographic_map
)

# Package metadata
__all__ = [
    # Core explainer
    'EEGModelExplainer',
    
    # Visualization functions
    'plot_channel_importance',
    'plot_temporal_attention',
    'plot_confusion_matrix',
    'plot_training_history',
    'plot_topographic_map',
]

# Module version
__version__ = '1.0.0'

# Module documentation
__docformat__ = 'google'


def _check_dependencies():
    """
    Check if optional dependencies are available.
    
    Raises:
        ImportError: If required dependencies are missing
    """
    missing = []
    
    try:
        import shap
    except ImportError:
        missing.append('shap')
    
    try:
        import lime
    except ImportError:
        missing.append('lime')
    
    try:
        import captum
    except ImportError:
        missing.append('captum')
    
    if missing:
        print(f"⚠️ Optional dependencies missing: {', '.join(missing)}")
        print("   Install with: pip install shap lime captum")
        return False
    return True


def available_methods() -> dict:
    """
    List all available explanation methods and their requirements.
    
    Returns:
        Dictionary mapping method names to availability status
    """
    methods = {
        'SHAP': {'available': False, 'requires': 'shap'},
        'LIME': {'available': False, 'requires': 'lime'},
        'Integrated Gradients': {'available': False, 'requires': 'captum'},
        'Saliency Maps': {'available': False, 'requires': 'captum'},
        'DeepLift': {'available': False, 'requires': 'captum'},
        'Temporal Attention': {'available': True, 'requires': None},
        'Channel Importance': {'available': True, 'requires': None},
        'Topographic Mapping': {'available': True, 'requires': None}
    }
    
    # Check availability
    try:
        import shap
        methods['SHAP']['available'] = True
    except ImportError:
        pass
    
    try:
        import lime
        methods['LIME']['available'] = True
    except ImportError:
        pass
    
    try:
        import captum
        methods['Integrated Gradients']['available'] = True
        methods['Saliency Maps']['available'] = True
        methods['DeepLift']['available'] = True
    except ImportError:
        pass
    
    return methods


# Print available methods on import (optional, can be disabled)
_VERBOSE = False  # Set to True to enable verbose output


if _VERBOSE:
    print("🔍 EEG-BCI Interpretability Module Loaded")
    print("   Available explanation methods:")
    for method, info in available_methods().items():
        status = "✅" if info['available'] else "❌"
        print(f"     {status} {method}")