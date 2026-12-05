"""Custom exceptions so callers can handle each failure mode explicitly."""


class SankranthiError(Exception):
    """Base class for all errors raised by this project."""


class ConfigError(SankranthiError):
    """Missing or invalid configuration (API key, model name, etc.)."""


class InvalidStateError(SankranthiError):
    """The user asked for a state that is not supported."""


class AnalysisError(SankranthiError):
    """Every state failed to produce a valid analysis."""


class ReportError(SankranthiError):
    """The report could not be written to disk."""
