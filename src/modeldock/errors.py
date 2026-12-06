"""Exceptions raised by modeldock."""


class ModeldockError(Exception):
    """Base class for every error modeldock raises on purpose."""


class SchemaError(ModeldockError):
    """The training data cannot be described as a request schema."""


class BundleError(ModeldockError):
    """A bundle cannot be written or read."""


class BundleIntegrityError(BundleError):
    """A bundle's files do not match what its manifest recorded."""
