"""Loads a test case's input and ground truth with a system's output."""

import polars as pl

from solantis_evals.config import MissingConfig
from solantis_evals.errors import ConfigError
from solantis_evals.validate_test_cases import TestCase


def read_table(path: str) -> pl.LazyFrame:
    """Read a CSV or Parquet table lazily, local or from storage.

    CSV columns are read as text, so nothing is guessed while reading, e.g.
    the id 007 stays 007. Parquet columns keep their types. The caller
    checks the ending first.

    Args:
        path: The table's path or storage address, ending in .csv or
            .parquet.

    Returns:
        The table.
    """
    if path.lower().endswith('.csv'):
        return pl.scan_csv(path, infer_schema=False)
    return pl.scan_parquet(path)


def mark_missing(
    table_lf: pl.LazyFrame, missing_config: MissingConfig
) -> pl.LazyFrame:
    """Turn every missing text cell into null.

    A text cell is missing when it equals one of the configured values,
    after removing spaces around it if strip_spaces is set. Cells of other
    types are missing only when they hold no value.

    Args:
        table_lf: The table.
        missing_config: What counts as missing, e.g. values [''] and
            strip_spaces True, which turns '' and '   ' into null.

    Returns:
        The table with null in every missing cell.
    """
    text_columns = [
        name
        for name, dtype in table_lf.collect_schema().items()
        if dtype == pl.String
    ]
    return table_lf.with_columns(
        pl.when(
            (
                pl.col(name).str.strip_chars()
                if missing_config.strip_spaces
                else pl.col(name)
            ).is_in(missing_config.values)
        )
        .then(None)
        .otherwise(pl.col(name))
        .alias(name)
        for name in text_columns
    )


def validate_table(
    input_lf: pl.LazyFrame, table_lf: pl.LazyFrame, id_columns: list[str]
) -> list[str]:
    """Validate a table against a test case's input, before comparing cells.

    Used for both tables compared with the input: the ground truth, when
    the test case loads, and each output a system returns. Either must
    hold the same columns, rows and ids as the input, or its cells can not
    be lined up with the input's.

    Args:
        input_lf: The test case's input.
        table_lf: The table validated, the ground truth or an output.
        id_columns: The columns that together identify a row; empty to match
            rows by their position.

    Returns:
        The errors found, e.g. ['4990 rows, the input has 5040']; empty
        when the table is valid.
    """
    errors = []
    # the same column names, in any order
    input_columns = input_lf.collect_schema().names()
    table_columns = table_lf.collect_schema().names()
    if sorted(input_columns) != sorted(table_columns):
        errors.append(
            f'columns {table_columns} differ from the input {input_columns}'
        )
    # the same number of rows
    input_rows = input_lf.select(pl.len()).collect().item()
    table_rows = table_lf.select(pl.len()).collect().item()
    if input_rows != table_rows:
        errors.append(f'{table_rows} rows, the input has {input_rows}')
    # the same id values, each as often, compared as text since the two
    # tables may type them apart
    if id_columns and not errors:
        input_ids = input_lf.select(pl.col(id_columns).cast(pl.String))
        table_ids = table_lf.select(pl.col(id_columns).cast(pl.String))
        if (
            not input_ids.sort(id_columns)
            .collect()
            .equals(table_ids.sort(id_columns).collect())
        ):
            errors.append(f'the {id_columns} values differ from the input')
    return errors


def load_tables(
    test_case: TestCase, missing_config: MissingConfig
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Load a test case's input and ground truth, ready to compare.

    Args:
        test_case: The test case, as validate_test_case returns it.
        missing_config: What counts as a missing cell.

    Returns:
        The input and the ground truth, with missing cells as null and the
        ground truth's columns in the input's order.

    Raises:
        ConfigError: The ground truth does not match the input.
    """
    input_lf = mark_missing(read_table(test_case.input), missing_config)
    truth_lf = mark_missing(read_table(test_case.truth), missing_config)
    # validate that the ground truth holds the same columns, rows and ids as
    # the input
    errors = validate_table(input_lf, truth_lf, test_case.id_columns)
    if errors:
        raise ConfigError(
            f'{test_case.path}: the ground truth does not match the input: '
            + '; '.join(errors)
        )
    return input_lf, truth_lf.select(input_lf.collect_schema().names())
