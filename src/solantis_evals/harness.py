"""Evaluates the outputs of a system against test cases."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version

import polars as pl

from solantis_evals.adapter import SystemOutput, run_adapter
from solantis_evals.compare_cells import (
    apply_accepted_answers,
    combine_tables,
    label_cells,
    read_accepted_answers,
)
from solantis_evals.config import EvalConfig
from solantis_evals.load_tables import mark_missing, read_table, validate_table
from solantis_evals.results import write_run_results
from solantis_evals.scores import score_run
from solantis_evals.validate_test_cases import TestCase

# the labels of the cells written to failed_cells.parquet
FAILURE_LABELS = ['incorrect', 'missed', 'fabricated', 'changed']


@dataclass(frozen=True)
class ScoredRunOutput:
    """The scores of the table one run of the adapter returned.

    Attributes:
        errors: Why the table was not scored, e.g. ['4990 rows, the input
            has 5040']; empty when it was scored.
        run_df: The whole table's counts, scores and passed, in one row.
        columns_df: The same per column, one row per column.
        failed_cells_lf: The cells labeled incorrect, missed, fabricated or
            changed, one row each.
        output_lf: The table as read, with missing cells as null; None when
            it can not be read.

    run_df, columns_df and failed_cells_lf are None when not scored.
    """

    errors: list[str]
    run_df: pl.DataFrame | None
    columns_df: pl.DataFrame | None
    failed_cells_lf: pl.LazyFrame | None
    output_lf: pl.LazyFrame | None


def score_run_output(
    test_case: TestCase,
    input_lf: pl.LazyFrame,
    truth_lf: pl.LazyFrame,
    output_path: str,
    config: EvalConfig,
) -> ScoredRunOutput:
    """Score the table one run of the adapter returned for a test case.

    Args:
        test_case: The test case, already validated.
        input_lf: Its input, with missing cells as null.
        truth_lf: Its ground truth, with missing cells as null.
        output_path: The table the adapter returned, .csv or .parquet,
            local or a storage address.
        config: The configuration, for what counts as missing and the
            thresholds.

    Returns:
        The scores, or the errors of a table that can not be read or does
        not match the input.

    Raises:
        ConfigError: The test case's accepted answers can not be used.
    """
    # ============================================================
    #  LOAD OUTPUT — the table the system returned for the test case,
    #  validated against the input; a broken output fails the run
    # ============================================================
    try:
        output_lf = mark_missing(read_table(output_path), config.missing)
        errors = validate_table(input_lf, output_lf, test_case.id_columns)
    # the table can not be read, e.g. the file does not exist or is not
    # valid CSV or Parquet
    except (OSError, pl.exceptions.PolarsError) as error:
        read_error = f'can not read {output_path}: {error}'
        return ScoredRunOutput([read_error], None, None, None, None)
    # the table was read, but its validation against the input failed
    if errors:
        return ScoredRunOutput(errors, None, None, None, output_lf)

    # ============================================================
    #  CLASSIFY OUTPUT CELLS — as correct, incorrect, missed,
    #  fabricated, correctly_unfilled or changed
    # ============================================================
    # one row per input row, with each column's input, ground truth and
    # output values side by side
    combined_lf = combine_tables(
        input_lf, truth_lf, output_lf, test_case.id_columns
    )
    # one row per labeled cell, with its truth, output and label
    labeled_lf = label_cells(combined_lf, test_case.id_columns)
    # only for a test case with accepted answers, relabel incorrect cells
    # whose output is one of their accepted values as correct
    if test_case.accepted_answers:
        accepted_lf = read_accepted_answers(test_case.accepted_answers)
        labeled_lf = apply_accepted_answers(labeled_lf, accepted_lf)

    # ============================================================
    #  SCORE RUN — accuracy, recall, fabrication and
    #  non_destructiveness, per column in columns_df and for the
    #  whole table in run_df
    # ============================================================
    run_df, columns_df = score_run(
        labeled_lf, input_lf, test_case.id_columns, config.thresholds
    )
    # the failed cells, one row per cell labeled incorrect, missed,
    # fabricated or changed, with its ids, row_number, column, truth, output
    # and label; empty, not None, when no cell failed
    failed_cells_lf = labeled_lf.filter(pl.col('label').is_in(FAILURE_LABELS))
    return ScoredRunOutput([], run_df, columns_df, failed_cells_lf, output_lf)


# the columns of run.parquet that describe the run, set by the harness
RUN_INFO_SCHEMA = pl.Schema(
    {
        # the evaluation's results folder name, e.g. '2026-11-28_0745_0.4.0'
        'evaluation_id': pl.String(),
        # the test case's path, e.g. 's3://bucket/test_cases/crm_accounts/v0'
        'test_case': pl.String(),
        # the run's number within its test case, 1 to runs_per_test_case
        'run_number': pl.Int64(),
        # the config's system_version, e.g. '0.4.0'
        'system_version': pl.String(),
        # the version of solantis-evals that scored the run, e.g. '0.1.0'
        'harness_version': pl.String(),
        # when the harness started and finished the run, adapter call and
        # scoring included, in UTC
        'harness_started_at': pl.Datetime('us', 'UTC'),
        'harness_finished_at': pl.Datetime('us', 'UTC'),
        # how long the adapter call took, the system's time alone
        'adapter_seconds': pl.Float64(),
        # the address of the table the adapter returned
        'output_path': pl.String(),
        # why the run failed, e.g. the adapter raised, or the table could not
        # be read or did not match the input; empty for a scored run
        'errors': pl.List(pl.String()),
    }
)
# the columns of run.parquet that count the cells of each label, and the
# input's cells with a value
CELL_COUNTS_SCHEMA = pl.Schema(
    {
        'correct_count': pl.Int64,
        'incorrect_count': pl.Int64,
        'missed_count': pl.Int64,
        'fabricated_count': pl.Int64,
        'correctly_unfilled_count': pl.Int64,
        'changed_count': pl.Int64,
        'input_not_null_count': pl.Int64,
    }
)
# the columns of run.parquet that hold the scores and whether the run passed
SCORES_SCHEMA = pl.Schema(
    {
        'accuracy': pl.Float64,
        'recall': pl.Float64,
        'fabrication': pl.Float64,
        'non_destructiveness': pl.Float64,
        'passed': pl.Boolean,
    }
)


def execute_run(
    test_case: TestCase,
    input_lf: pl.LazyFrame,
    truth_lf: pl.LazyFrame,
    run_number: int,
    adapter: Callable[[str, list[str], str], SystemOutput],
    run_dir: str,
    evaluation_id: str,
    config: EvalConfig,
) -> pl.DataFrame:
    """Run the adapter once on a test case, score its table, save the results.

    Args:
        test_case: The test case, already validated.
        input_lf: Its input, with missing cells as null.
        truth_lf: Its ground truth, with missing cells as null.
        run_number: The run's number within the test case, from 1.
        adapter: The adapter function, as import_adapter returns it.
        run_dir: The run's folder in the results, local or a storage
            address.
        evaluation_id: The evaluation's results folder name, e.g.
            '2026-11-28_0745_0.4.0'.
        config: The configuration.

    Returns:
        The run as one row, as saved in run.parquet.
    """
    # ============================================================
    #  RUN ADAPTER
    # ============================================================
    harness_started_at = datetime.now(UTC)
    # run the adapter for one test case, giving the SystemOutput it
    # returned, or None and its errors
    adapter_run = run_adapter(adapter, test_case, run_dir)
    system_output = adapter_run.output
    errors = list(adapter_run.errors)

    # ============================================================
    #  SCORE RUN RESULTS
    # ============================================================
    scored = None
    if system_output is not None:
        # score the run's output table against the ground truth
        scored = score_run_output(
            test_case, input_lf, truth_lf, system_output.output_path, config
        )
        # add the scoring's errors, e.g. a table that does not match the
        # input, to the adapter's
        errors.extend(scored.errors)
    harness_finished_at = datetime.now(UTC)

    # ============================================================
    #  CONSTRUCT RUN RESULTS
    # ============================================================
    keys = {
        'evaluation_id': evaluation_id,
        'test_case': test_case.path,
        'run_number': run_number,
    }
    # the run's description, one row
    run_info_df = pl.DataFrame(
        [
            {
                **keys,
                'system_version': config.system_version,
                'harness_version': version('solantis-evals'),
                'harness_started_at': harness_started_at,
                'harness_finished_at': harness_finished_at,
                'adapter_seconds': adapter_run.seconds,
                'output_path': (
                    system_output.output_path if system_output else None
                ),
                'errors': errors,
            }
        ],
        schema=RUN_INFO_SCHEMA,
    )
    # the run's cell counts and scores, or nulls and passed false for a run
    # that was not scored
    scores_schema = pl.Schema({**CELL_COUNTS_SCHEMA, **SCORES_SCHEMA})
    if scored is not None and scored.run_df is not None:
        scores_df = scored.run_df.select(scores_schema.names()).cast(
            scores_schema
        )
    else:
        scores_df = pl.DataFrame(
            [{**dict.fromkeys(scores_schema), 'passed': False}],
            schema=scores_schema,
        )
    # the run passes only if, besides every column passing, the adapter call
    # also stayed within max_time_seconds; None is not checked
    max_seconds = config.thresholds.max_time_seconds
    if max_seconds is not None:
        within_time = adapter_run.seconds <= max_seconds
        scores_df = scores_df.with_columns(
            pl.col('passed') & pl.lit(within_time)
        )
    row_parts = [run_info_df, scores_df]
    # add the adapter's metadata columns to the run's row, each key prefixed
    # with adapter_metadata_, e.g. adapter_metadata_cost_usd, so no key can
    # overwrite a harness column
    if system_output is not None and system_output.metadata:
        metadata = {
            f'adapter_metadata_{key}': value
            for key, value in system_output.metadata.items()
        }
        row_parts.append(pl.DataFrame([metadata]))
    # put the description, the counts and scores, and the metadata side by
    # side into the run's one row
    run_df = pl.concat(row_parts, how='horizontal', strict=True)

    # the run's keys as columns, added in front of the per-column scores and
    # the failed cells so they join with run.parquet
    key_columns = [
        pl.lit(value, RUN_INFO_SCHEMA[name]).alias(name)
        for name, value in keys.items()
    ]
    # add the key columns to the per-column scores and the failed cells,
    # which exist only for a scored run
    columns_df = None
    if scored is not None and scored.columns_df is not None:
        columns_df = scored.columns_df.select(*key_columns, pl.all())
    failed_cells_lf = None
    if scored is not None and scored.failed_cells_lf is not None:
        failed_cells_lf = scored.failed_cells_lf.select(*key_columns, pl.all())
    # the run's output table, only when outputs are saved with the results
    output_table_lf = None
    if config.save_outputs and scored is not None:
        output_table_lf = scored.output_lf

    # ============================================================
    #  SAVE RUN RESULTS
    # ============================================================
    # write run.parquet, columns.parquet, failed_cells.parquet and
    # output.parquet into the run's folder, local or in storage
    write_run_results(
        run_dir, run_df, columns_df, failed_cells_lf, output_table_lf
    )
    return run_df
