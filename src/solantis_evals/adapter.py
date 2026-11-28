"""Connects the system under test through its adapter function."""

import importlib
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from solantis_evals.errors import ConfigError
from solantis_evals.validate_test_cases import TestCase


@dataclass(frozen=True)
class SystemOutput:
    """What an adapter function returns for one run.

    Attributes:
        output_path: The filled table the system wrote, .csv or .parquet,
            local or a storage address.
        metadata: Values the system records with the run, which are not
            evaluated, e.g. {'run_id': 'a41c9e07', 'cost_usd': 1.42}. Each
            key becomes a column of the run's results, unchanged.
    """

    output_path: str
    metadata: dict[str, str | float] = field(default_factory=dict)


def import_adapter(
    object_reference: str,
) -> Callable[[str, list[str], str], SystemOutput]:
    """Import the adapter function the config's adapter field points to.

    Args:
        object_reference: The adapter as module:function, already checked
            for that format, e.g. 'my_system:fill_table'.

    Returns:
        The adapter function, called as adapter(input_path, source_paths,
        output_dir) for each run.

    Raises:
        ConfigError: The module can not be imported, or holds no function
            of that name.
    """
    # split the reference into the module's import path and the function's
    # name, e.g. 'my_system' and 'fill_table'
    module_name, function_name = object_reference.split(':')
    # make modules in the folder the command runs in importable, e.g.
    # my_system.py, as python itself does for a script's folder
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    # validate that the module exists and can be imported
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise ConfigError(f'can not import {module_name}: {error}') from error
    # validate that the module defines something of that name
    adapter = getattr(module, function_name, None)
    if adapter is None:
        raise ConfigError(f'{module_name} has no function {function_name}')
    # validate that it can be called, so it is not e.g. a constant
    if not callable(adapter):
        raise ConfigError(f'{module_name}.{function_name} is not a function')
    return adapter


@dataclass(frozen=True)
class AdapterRun:
    """One call of the adapter function, for one run of a test case.

    Attributes:
        output: What the adapter returned; None when the run failed.
        seconds: The wall-clock time of the call, also for a failed run.
        errors: Why the run failed, e.g. ['RuntimeError: Solantis run
            714fddc7 failed']; empty when the adapter returned a
            SystemOutput.
    """

    output: SystemOutput | None
    seconds: float
    errors: list[str]


def run_adapter(
    adapter: Callable[[str, list[str], str], SystemOutput],
    test_case: TestCase,
    output_dir: str,
) -> AdapterRun:
    """Run the system under test once on a test case, through its adapter.

    Args:
        adapter: The adapter function, as import_adapter returns it.
        test_case: The test case, whose input and source paths are passed
            to the adapter, local or storage addresses.
        output_dir: The local folder for this run's output, created here.

    Returns:
        The adapter's output, the call's seconds and the run's errors.
    """
    # create the run's empty folder for the adapter to write its output into
    os.makedirs(output_dir, exist_ok=True)
    # call the adapter and measure the wall-clock seconds of the call
    started = time.perf_counter()
    try:
        output = adapter(test_case.input, test_case.sources, output_dir)
    except Exception as error:
        # an adapter that raises fails this run only, the evaluation goes on
        seconds = time.perf_counter() - started
        return AdapterRun(None, seconds, [f'{type(error).__name__}: {error}'])
    seconds = time.perf_counter() - started
    # validate that the adapter returned a SystemOutput
    if not isinstance(output, SystemOutput):
        name = getattr(adapter, '__name__', 'the adapter')
        return AdapterRun(
            None,
            seconds,
            [f'{name} returned {type(output).__name__}, not SystemOutput'],
        )
    return AdapterRun(output, seconds, [])
