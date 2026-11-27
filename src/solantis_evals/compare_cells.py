"""Compares a system's filled table with a test case's ground truth."""

import polars as pl

# how far apart two numbers may be, relative to their size, and still match
NUMBER_TOLERANCE = 1e-6


def values_match(truth: pl.Expr, filled: pl.Expr) -> pl.Expr:
    """Tell for each row whether a filled value matches the truth.

    Two values match when their text is equal without surrounding spaces,
    or when both read as numbers that are equal up to NUMBER_TOLERANCE.

    Args:
        truth: The ground truth's column, e.g. pl.col('unit_price_truth').
        filled: The filled table's column, e.g. pl.col('unit_price_filled').

    Returns:
        A boolean per row, False where either value is missing.
    """
    # the same text, without surrounding spaces, case-sensitive
    truth_text = truth.cast(pl.String).str.strip_chars()
    filled_text = filled.cast(pl.String).str.strip_chars()
    texts_match = (truth_text == filled_text).fill_null(False)

    # or both read as numbers, equal up to the tolerance, e.g. 590 and 590.0,
    # or 410295.6 and 410295.60000001
    truth_number = truth_text.cast(pl.Float64, strict=False)
    filled_number = filled_text.cast(pl.Float64, strict=False)
    allowed_difference = NUMBER_TOLERANCE * truth_number.abs().clip(1)
    difference = (truth_number - filled_number).abs()
    numbers_match = (difference <= allowed_difference).fill_null(False)

    return texts_match | numbers_match


def align_tables(
    input_lf: pl.LazyFrame,
    truth_lf: pl.LazyFrame,
    output_lf: pl.LazyFrame,
    id_columns: list[str],
) -> pl.LazyFrame:
    """Put the input, the ground truth and an output side by side, by row.

    Args:
        input_lf: The input.
        truth_lf: The ground truth.
        output_lf: A system's output.
        id_columns: The columns that together identify a row; empty to match
            rows by their position.

    The three tables must hold the same ids, each as often, which
    validate_table checks first. Sorted by their ids, the tables then hold
    the same rows in the same order, so they can sit side by side without
    a join. Identical duplicate rows keep their order, so the first copy
    lines up with the first copy. Without id_columns, the tables are
    already in order.

    Returns:
        One row per input row, sorted by the id columns. For id_columns
        ['id'] and one other column, city:

            id  row_number  city__input  city__truth  city__output
            a   0           null         Porto        Porto
            b   1           Lyon         Lyon         Lyon

        row_number is the row's position in the input, from 0.
    """
    # all columns but the id columns
    value_columns = [
        name
        for name in input_lf.collect_schema().names()
        if name not in id_columns
    ]
    # the input's row positions, which accepted_answers.json refers to
    input_lf = input_lf.with_row_index('row_number')

    aligned_lfs = []
    for table_name, table_lf in (
        ('input', input_lf),
        ('truth', truth_lf),
        ('output', output_lf),
    ):
        # sort by the ids as text, so ids typed apart, e.g. 7 and '7', sort
        # the same way in every table
        if id_columns:
            table_lf = table_lf.sort(
                [pl.col(name).cast(pl.String) for name in id_columns],
                maintain_order=True,
            )
        # the columns that identify a row, the ids and row_number, are taken
        # from the input only, since the three tables hold the same ones
        key_columns = (
            [*id_columns, 'row_number'] if table_name == 'input' else []
        )
        # add the table's name to each value column, e.g. city becomes
        # city__truth, so the three tables' columns get distinct names
        suffixed_columns = [
            pl.col(name).alias(f'{name}__{table_name}')
            for name in value_columns
        ]
        aligned_lfs.append(table_lf.select(*key_columns, *suffixed_columns))

    # concatenate the three tables horizontally, so the first row of each
    # table forms the first row of the result, the second the second, ...
    return pl.concat(aligned_lfs, how='horizontal', strict=True)


def label_cells(
    aligned_lf: pl.LazyFrame, id_columns: list[str]
) -> pl.LazyFrame:
    """Label every cell that was missing in the input or got changed.

    A cell that is null in the input is classified by its ground truth and
    output values:

        truth     output               label
        not null  equals the truth     correct
        not null  differs from it      incorrect
        not null  null                 missed
        null      not null             fabricated
        null      null                 correctly_unfilled

    A cell that is not null in the input is labeled changed when its output
    value differs from its input value or is null. Unchanged cells get no
    row. Values are compared with values_match.

    Args:
        aligned_lf: One row per input row, holding the id columns,
            row_number and, for each value column, its input, ground truth
            and output values as {column}__input, {column}__truth and
            {column}__output, e.g. city__input, city__truth, city__output.
        id_columns: The columns that together identify a row.

    Returns:
        One row per labeled cell, e.g. for id_columns ['id']:

            id  row_number  column  truth  output  label
            a   0           city    Porto  Faro    incorrect
    """
    # the value columns, found by their __input copy in the aligned table
    value_columns = [
        name.removesuffix('__input')
        for name in aligned_lf.collect_schema().names()
        if name.endswith('__input')
    ]
    labeled_lfs = []
    for name in value_columns:
        input_value = pl.col(f'{name}__input')
        truth_value = pl.col(f'{name}__truth')
        output_value = pl.col(f'{name}__output')
        was_missing = input_value.is_null()
        can_be_filled = truth_value.is_not_null()
        was_filled = output_value.is_not_null()

        # conditions are checked top to bottom and the first true one sets
        # the label, so incorrect only gets cells that were not correct;
        # a cell matching no condition is unchanged and gets null
        label = (
            pl.when(was_missing & values_match(truth_value, output_value))
            .then(pl.lit('correct'))
            .when(was_missing & can_be_filled & was_filled)
            .then(pl.lit('incorrect'))
            .when(was_missing & can_be_filled)
            .then(pl.lit('missed'))
            .when(was_missing & was_filled)
            .then(pl.lit('fabricated'))
            .when(was_missing)
            .then(pl.lit('correctly_unfilled'))
            .when(~values_match(input_value, output_value))
            .then(pl.lit('changed'))
        )
        # this column's cells as a table with the columns id, row_number,
        # column, truth, output and label, keeping only the rows with
        # labeled cells
        labeled_lfs.append(
            aligned_lf.select(
                *id_columns,
                'row_number',
                pl.lit(name).alias('column'),
                truth_value.cast(pl.String).alias('truth'),
                output_value.cast(pl.String).alias('output'),
                label.alias('label'),
            ).filter(pl.col('label').is_not_null())
        )
    # concatenate the tables with per-column results vertically, they hold
    # exactly the same columns. If more than one cell was labeled in an
    # input row, that row is duplicated in this output, once per labeled cell
    return pl.concat(labeled_lfs)
