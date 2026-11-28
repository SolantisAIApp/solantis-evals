"""Writes an evaluation's results, to a local folder or to storage."""

import os

import fsspec
import polars as pl
from fsspec.implementations.local import LocalFileSystem

from solantis_evals.validate_test_cases import join_path

# the file that marks a run as saved, written after the run's other files
RUN_FILE = 'run.parquet'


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
    file_system, _ = fsspec.core.url_to_fs(run_dir)
    local = isinstance(file_system, LocalFileSystem)
    # a local run folder is created first, since a file can only be written
    # into an existing folder; storage has no folders to create
    if local:
        os.makedirs(run_dir, exist_ok=True)
    # pair each table with its file name, then write each table the run has.
    # columns_df and failed_cells_lf are None for a run that failed before
    # scoring, output_lf is None when save_outputs is false
    for file_name, table in (
        ('columns.parquet', columns_df),
        ('failed_cells.parquet', failed_cells_lf),
        ('output.parquet', output_lf),
    ):
        if table is not None:
            # stream the table into the Parquet file, without loading all
            # of it into memory
            table.lazy().sink_parquet(join_path(run_dir, file_name))
    # write run.parquet last, locally via a temporary file and a rename, so
    # it is never left half written
    run_path = join_path(run_dir, RUN_FILE)
    if local:
        run_df.write_parquet(f'{run_path}.tmp')
        os.replace(f'{run_path}.tmp', run_path)
    else:
        run_df.lazy().sink_parquet(run_path)
