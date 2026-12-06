"""Package a trained scikit-learn model with its input schema and serve it as a REST API."""

from .bundle import Bundle, load, pack
from .errors import BundleError, BundleIntegrityError, ModeldockError, SchemaError
from .schema import FeatureSpec, Schema
from .service import create_app

__all__ = [
    "Bundle",
    "BundleError",
    "BundleIntegrityError",
    "FeatureSpec",
    "ModeldockError",
    "Schema",
    "SchemaError",
    "create_app",
    "load",
    "pack",
]
__version__ = "0.1.0"
