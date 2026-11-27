"""Reads the configuration: the defaults, with a user's settings on top."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

DEFAULT_CONFIG_FILE = 'default_config.yaml'


class ConfigError(ValueError):
    """The configuration can not be used, e.g. a setting is out of range."""


class MissingConfig(BaseModel):
    """What counts as a missing cell."""

    model_config = ConfigDict(extra='forbid')

    values: list[str]
    strip_spaces: bool


class TargetsConfig(BaseModel):
    """The targets every run must meet; None means not checked."""

    model_config = ConfigDict(extra='forbid')

    min_accuracy: float | None = Field(ge=0, le=1)
    min_recall: float | None = Field(ge=0, le=1)
    max_fabrication: float | None = Field(ge=0, le=1)
    min_non_destructiveness: float | None = Field(ge=0, le=1)
    max_time_seconds: float | None = Field(gt=0)


class EvalConfig(BaseModel):
    """Every setting of an evaluation, as described in default_config.yaml."""

    model_config = ConfigDict(extra='forbid', coerce_numbers_to_str=True)

    missing: MissingConfig
    targets: TargetsConfig
    runs_per_test_case: int = Field(ge=1)
    # a test case passes when at least this share of its runs meets every
    # target, e.g. 0.9 means 9 of 10 runs
    min_run_pass_rate: float = Field(ge=0, le=1)
    # the system generalizes when at least this share of the test cases pass
    min_generalization_rate: float = Field(ge=0, le=1)
    # one path per test case, to its folder; see the README's Test cases
    test_cases: list[str]
    results_dir: Path
    system_version: str | None


def read_settings(text: str, source: str) -> dict[str, Any]:
    """Parse YAML text that holds settings.

    Args:
        text: The YAML text.
        source: Where the text comes from, for error messages.

    Returns:
        The settings, e.g. {'targets': {'min_recall': 0.5}}; an empty
        dict for an empty file.

    Raises:
        ConfigError: The text is not valid YAML, or not a set of settings.
    """
    try:
        settings = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ConfigError(f'{source} is not valid YAML: {error}') from error
    if settings is None:
        return {}
    if not isinstance(settings, dict):
        raise ConfigError(
            f'{source} must hold settings as name: value lines, '
            f'not a {type(settings).__name__}'
        )
    return settings


def merge_settings(
    defaults: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    """Lay a user's settings over the defaults.

    Groups of settings are merged setting by setting, so a user changes one
    target without repeating the others. Any other value, a list included,
    replaces the default.

    Args:
        defaults: The default settings.
        overrides: The user's settings.

    Returns:
        The merged settings.
    """
    merged = dict(defaults)
    for name, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(name), dict):
            merged[name] = merge_settings(merged[name], value)
        else:
            merged[name] = value
    return merged


def describe_errors(error: ValidationError, source: str) -> str:
    """Turn validation errors into one message naming each setting.

    Args:
        error: Pydantic's validation error.
        source: The user's config file, for the message.

    Returns:
        The message, e.g. 'config.yaml: targets.min_accuracy: Input should be
        less than or equal to 1'.
    """
    lines = [
        f'{".".join(str(part) for part in item["loc"])}: {item["msg"]}'
        for item in error.errors()
    ]
    return f'{source}: ' + '; '.join(lines)


def load_config(path: str | Path | None = None) -> EvalConfig:
    """Load the configuration of an evaluation.

    Args:
        path: The user's config file, holding only the settings that differ
            from the defaults. None uses the defaults.

    Returns:
        The checked configuration.

    Raises:
        ConfigError: The file is missing or unreadable, or a setting is
            unknown or out of range.
    """
    # the defaults file ships inside the package, next to this module
    default_text = Path(__file__).with_name(DEFAULT_CONFIG_FILE).read_text()
    settings = read_settings(default_text, DEFAULT_CONFIG_FILE)
    source = DEFAULT_CONFIG_FILE
    if path is not None:
        path = Path(path)
        source = str(path)
        try:
            user_text = path.read_text()
        except OSError as error:
            raise ConfigError(f'can not read {path}: {error}') from error
        settings = merge_settings(settings, read_settings(user_text, source))
    try:
        return EvalConfig.model_validate(settings)
    except ValidationError as error:
        raise ConfigError(describe_errors(error, source)) from error
