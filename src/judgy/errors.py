"""Errors that should stop the pipeline with a clear message instead of a traceback."""


class JudgyError(Exception):
    """Base class for expected pipeline failures."""


class ConfigError(JudgyError):
    """The configuration file is missing or invalid."""


class DatasetError(JudgyError):
    """The input file is missing, empty or does not match the column map."""


class LLMError(JudgyError):
    """The provider cannot be reached or the API key is missing."""


class DecisionError(JudgyError):
    """A decision strategy or custom hook failed."""


class ArtifactError(JudgyError):
    """Artifact download, storage or ontology extraction failed."""
