"""Evaluates the outputs of a system against test cases."""

from dataclasses import dataclass

import polars as pl

from solantis_evals.compare_cells import (
    align_tables,
    apply_accepted_answers,
    label_cells,
    read_accepted_answers,
)
from solantis_evals.config import EvalConfig
from solantis_evals.load_tables import (
    load_tables,
    mark_missing,
    read_table,
    validate_table,
)
from solantis_evals.scores import score_run
from solantis_evals.validate_test_cases import validate_test_case


@dataclass(frozen=True)
class RunResult:
    """The evaluation of one run, the output a system returned for a test case.

    Attributes:
        test_case: The test case's folder, e.g. 's3://bucket/crm/v0'.
        output_path: The output's path or storage address.
        errors: Why the output could not be scored, e.g. ['4990 rows, the
            input has 5040']; empty when it was scored.
        run_df: The scores of the output's whole table, in one row; None
            when the output could not be scored. Its columns are the number
            of cells labeled correct, incorrect, missed, fabricated,
            correctly_unfilled and changed, input_not_null (the number of
            cells with a value in the input), the scores accuracy, recall,
            fabrication and non_destructiveness, and passed, true when
            every column of the table met every threshold.
        columns_df: The scores of each column of the output, one row per
            column; None when the output could not be scored. The same
            schema as run_df, plus a first column, 'column', holding the
            column's name. Here passed is true when that column met every
            threshold.
    """

    test_case: str
    output_path: str
    errors: list[str]
    run_df: pl.DataFrame | None
    columns_df: pl.DataFrame | None

    @property
    def passed(self) -> bool:
        """True when the output was scored and every column passed."""
        # the run passes when the output was valid and every column met
        # every threshold
        return self.run_df is not None and bool(self.run_df['passed'].item())


def evaluate_output(
    test_case_path: str, output_path: str, config: EvalConfig
) -> RunResult:
    """Score one output of a system against a test case's ground truth.

    Args:
        test_case_path: The test case's folder, local or a storage address,
            e.g. 's3://bucket/test_cases/crm/v0'.
        output_path: The table the system returned for the test case's
            input, .csv or .parquet, local or a storage address.
        config: The evaluation's configuration, for what counts as missing
            and the thresholds.

    Returns:
        The run's result. An output that can not be read, or does not hold
        the same columns, rows and ids as the input, is not scored and
        fails with its errors.

    Raises:
        ConfigError: The test case, its tables or its accepted answers can
            not be used.
    """
    # ============================================================
    #  VALIDATE TEST CASE — load its input and ground truth
    # ============================================================
    test_case = validate_test_case(test_case_path)
    input_lf, truth_lf = load_tables(test_case, config.missing)

    # ============================================================
    #  LOAD OUTPUT — the table the system returned for the test case,
    #  validated against the input; a broken output fails the run
    # ============================================================
    try:
        output_lf = mark_missing(read_table(output_path), config.missing)
        errors = validate_table(input_lf, output_lf, test_case.id_columns)
    except (OSError, pl.exceptions.PolarsError) as error:
        errors = [f'can not read {output_path}: {error}']
    if errors:
        return RunResult(test_case.path, output_path, errors, None, None)

    # ============================================================
    #  CLASSIFY OUTPUT CELLS — as correct, incorrect, missed,
    #  fabricated, correctly_unfilled or changed
    # ============================================================
    # one row per input row, with each column's input, ground truth and
    # output values side by side
    aligned_lf = align_tables(
        input_lf, truth_lf, output_lf, test_case.id_columns
    )
    # one row per labeled cell, with its truth, output and label
    labeled_lf = label_cells(aligned_lf, test_case.id_columns)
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
    return RunResult(test_case.path, output_path, [], run_df, columns_df)
