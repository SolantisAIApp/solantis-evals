"""The error raised when the harness can not run."""


class ConfigError(ValueError):
    """The config, a test case or its tables can not be used.

    Found before any run, so the evaluation stops.
    """
