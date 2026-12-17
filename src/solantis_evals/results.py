"""Writes an evaluation's results, to a local folder or to storage."""

import os
from typing import Any

import fsspec
import polars as pl
import yaml
from fsspec.implementations.local import LocalFileSystem

from solantis_evals.errors import ConfigError
from solantis_evals.validate_test_cases import file_exists, join_path

# the file with a run's results in one row; it marks the run as saved, so it
# is written after the run's other files
RUN_RESULTS_FILENAME = 'run.parquet'
# the file with a run's scores per column
COLUMN_RESULTS_FILENAME = 'columns.parquet'
# the file with a run's cells labeled incorrect, missed, fabricated or changed
FAILED_CELLS_FILENAME = 'failed_cells.parquet'
# the file with the table a run scored, unless save_outputs is false
OUTPUT_TABLE_FILENAME = 'output.parquet'
# the file with an evaluation's results per test case
TEST_CASE_RESULTS_FILENAME = 'test_cases.parquet'
# the file that describes an evaluation, its config and its result
EVALUATION_SUMMARY_FILENAME = 'evaluation.yaml'


def write_evaluation_summary(
    evaluation_dir: str, summary: dict[str, Any]
) -> None:
    """Write an evaluation's summary to evaluation.yaml in its folder.

    evaluate builds the summary and writes it twice. At the start, with
    result null, so an evaluation that crashes still records the config
    its runs used, which resuming it checks against. At the end, with
    result filled in. evaluation.yaml then reads:

        evaluation_id: 2026-11-28_0945_0.4.0
        harness_version: 0.1.0
        system_version: 0.4.0
        started_at: '2026-11-28T09:45:12+00:00'
        finished_at: '2026-11-28T10:02:40+00:00'   # null until the end
        config:                                    # the full config used
          adapter: solantis_harness:fill_table
          ...
        result:                                    # null until the end
          test_cases: 2
          test_cases_passed: 1
          generalization_rate: 0.5
          passed: false

    Args:
        evaluation_dir: The evaluation's folder, local or a storage address,
            e.g. 's3://bucket/results/2026-11-28_0945_0.4.0'.
        summary: The summary evaluate builds, with the keys above.

    Returns:
        Nothing; evaluation.yaml is written into evaluation_dir.
    """
    # auto_mkdir creates the local folder first if it does not exist yet
    path = join_path(evaluation_dir, EVALUATION_SUMMARY_FILENAME)
    with fsspec.open(path, 'w', auto_mkdir=True) as file:
        yaml.safe_dump(summary, file, sort_keys=False)


def is_local(path: str) -> bool:
    """Check that a path is on this machine, not in cloud storage.

    Args:
        path: A local path or a storage address, e.g. 's3://bucket/results'.

    Returns:
        True for a local path, False for a storage address.
    """
    file_system, _ = fsspec.core.url_to_fs(path)
    local = isinstance(file_system, LocalFileSystem)
    return local


def write_run_results(
    run_dir: str,
    run_df: pl.DataFrame,
    columns_df: pl.DataFrame | None = None,
    failed_cells_lf: pl.LazyFrame | None = None,
    output_lf: pl.LazyFrame | None = None,
) -> None:
    """Write one run's results as Parquet files into the run's folder.

    Writes columns.parquet, failed_cells.parquet and output.parquet, then
    run.parquet.

    Args:
        run_dir: The run's folder, local or a storage address, e.g.
            's3://bucket/results/2026-11-28_0745_0.4.0/runs/crm/v0/run_1'.
        run_df: The run as one row, its scores, errors and metadata,
            written to run.parquet.
        columns_df: The scores per column, written to columns.parquet;
            None for a run that failed before scoring.
        failed_cells_lf: The cells labeled incorrect, missed, fabricated or
            changed, written to failed_cells.parquet; None for a run that
            failed before scoring.
        output_lf: The scored output table, written to output.parquet; None
            when outputs are not saved or the run has no output.

    Returns:
        Nothing; the files are written into run_dir.
    """
    local = is_local(run_dir)
    # a local run folder is created first, since a file can only be written
    # into an existing folder; storage has no folders to create
    if local:
        os.makedirs(run_dir, exist_ok=True)
    # pair each table with its file name, then write each table the run has.
    # columns_df and failed_cells_lf are None for a run that failed before
    # scoring, output_lf is None when save_outputs is false
    for file_name, table in (
        (COLUMN_RESULTS_FILENAME, columns_df),
        (FAILED_CELLS_FILENAME, failed_cells_lf),
        (OUTPUT_TABLE_FILENAME, output_lf),
    ):
        if table is not None:
            # stream the table into the Parquet file, without loading all
            # of it into memory
            table.lazy().sink_parquet(join_path(run_dir, file_name))
    # write run.parquet last, locally via a temporary file and a rename, so
    # it is never left half written
    run_path = join_path(run_dir, RUN_RESULTS_FILENAME)
    if local:
        run_df.write_parquet(f'{run_path}.tmp')
        os.replace(f'{run_path}.tmp', run_path)
    else:
        run_df.lazy().sink_parquet(run_path)


def read_evaluation_summary(evaluation_dir: str) -> dict[str, Any]:
    """Read an evaluation's evaluation.yaml, to resume the evaluation.

    Args:
        evaluation_dir: The evaluation's folder, local or a storage address.

    Returns:
        The summary write_evaluation_summary wrote, with its config.

    Raises:
        ConfigError: The folder holds no evaluation.yaml.
    """
    path = join_path(evaluation_dir, EVALUATION_SUMMARY_FILENAME)
    if not file_exists(path):
        raise ConfigError(
            f'{evaluation_dir} is not an evaluation folder: it holds no '
            f'{EVALUATION_SUMMARY_FILENAME}'
        )
    with fsspec.open(path, 'r') as file:
        return yaml.safe_load(file)


def read_run_results(run_dir: str) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Read a saved test case run's results back, to resume an evaluation.

    Args:
        run_dir: The run's folder, local or a storage address.

    Returns:
        The run's row from run.parquet, and its per-column scores from
        columns.parquet, or None for a run that was not scored.
    """
    run_results_path = join_path(run_dir, RUN_RESULTS_FILENAME)
    run_df = pl.read_parquet(run_results_path)
    column_results_path = join_path(run_dir, COLUMN_RESULTS_FILENAME)
    columns_df = (
        pl.read_parquet(column_results_path)
        if file_exists(column_results_path)
        else None
    )
    return run_df, columns_df
