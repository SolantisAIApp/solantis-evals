"""Reads the configuration: the defaults, with a user's settings on top."""

import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from solantis_evals.errors import ConfigError

DEFAULT_CONFIG_FILE = 'default_config.yaml'
# an object reference, a module's import path and a function name joined by
# a colon, e.g. my_package.adapters:fill_table. Each name starts with a
# letter or underscore, and the import path may hold dots
OBJECT_REFERENCE = re.compile(r'^[A-Za-z_]\w*(\.[A-Za-z_]\w*)*:[A-Za-z_]\w*$')


class MissingConfig(BaseModel):
    """What counts as a missing cell."""

    model_config = ConfigDict(extra='forbid')

    values: list[str]
    strip_spaces: bool


class ThresholdsConfig(BaseModel):
    """The thresholds every run must meet; None means not checked."""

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
    thresholds: ThresholdsConfig
    runs_per_test_case: int = Field(ge=1)
    # the maximum number of runs executed concurrently
    max_parallel_runs: int = Field(ge=1)
    # a test case passes when at least this share of its runs meets every
    # threshold, e.g. 0.9 means 9 of 10 runs
    min_run_pass_rate: float = Field(ge=0, le=1)
    # the system generalizes when at least this share of the test cases pass
    min_generalization_rate: float = Field(ge=0, le=1)
    # one path per test case, to its folder; see the README's Test cases
    test_cases: list[str]
    # the adapter function that runs the system under test, as an object
    # reference, e.g. my_system:fill_table
    adapter: str
    # a local folder or a storage address, e.g. s3://my-bucket/evals/results
    results_dir: str
    # true copies each scored output table to output.parquet in its run
    # folder; false records only output_path, the address the adapter
    # returned, in run.parquet
    save_outputs: bool
    system_version: str | None

    @field_validator('adapter')
    @classmethod
    def check_object_reference(cls, value: str) -> str:
        """Check that the adapter is written as module:function.

        Args:
            value: The adapter as written in the config.

        Returns:
            The adapter, unchanged.

        Raises:
            ValueError: The adapter is not an object reference.
        """
        if not OBJECT_REFERENCE.match(value):
            raise ValueError(
                'must be module:function, e.g. my_system:fill_table, '
                f'not {value!r}'
            )
        return value


def read_settings(text: str, source: str) -> dict[str, Any]:
    """Parse YAML text that holds settings.

    Args:
        text: The YAML text.
        source: Where the text comes from, for error messages.

    Returns:
        The settings, e.g. {'thresholds': {'min_recall': 0.5}}; an empty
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
    threshold without repeating the others. Any other value, a list included,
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
        The message, e.g. 'config.yaml: thresholds.min_accuracy: Input should
        be less than or equal to 1'.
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
    # the adapter has no default, every config must name one
    if settings.get('adapter') is None:
        raise ConfigError(
            f'{source}: adapter is missing. Point it to your adapter '
            'function as module:function, e.g. adapter: my_system:fill_table'
        )
    try:
        return EvalConfig.model_validate(settings)
    except ValidationError as error:
        raise ConfigError(describe_errors(error, source)) from error


def find_changed_settings(
    saved_config: dict[str, Any], config: EvalConfig
) -> list[str]:
    """Name the settings that differ from those an evaluation started with.

    max_parallel_runs and results_dir may differ, since they do not change
    an evaluation's results.

    Args:
        saved_config: The config saved in the evaluation's evaluation.yaml.
        config: The config the evaluation is resumed with.

    Returns:
        One text per differing setting, e.g. ['thresholds.min_recall: 0.7 in
        the evaluation, 0.8 now']; empty when none differs.
    """
    changed_settings = []
    for key, value in config.model_dump(mode='json').items():
        if key in ('max_parallel_runs', 'results_dir'):
            continue
        saved_value = saved_config.get(key)
        # a group of settings, e.g. thresholds, is compared key by key, so
        # the message names the one that changed
        if isinstance(value, dict) and isinstance(saved_value, dict):
            for nested_key, nested_value in value.items():
                if saved_value.get(nested_key) != nested_value:
                    changed_settings.append(
                        f'{key}.{nested_key}: {saved_value.get(nested_key)} '
                        f'in the evaluation, {nested_value} now'
                    )
        elif saved_value != value:
            changed_settings.append(
                f'{key}: {saved_value} in the evaluation, {value} now'
            )
    return changed_settings
