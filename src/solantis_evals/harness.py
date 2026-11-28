"""Evaluates the outputs of a system against test cases."""

from dataclasses import dataclass

import polars as pl

from solantis_evals.compare_cells import (
    apply_accepted_answers,
    combine_tables,
    label_cells,
    read_accepted_answers,
)
from solantis_evals.config import EvalConfig
from solantis_evals.load_tables import mark_missing, read_table, validate_table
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
