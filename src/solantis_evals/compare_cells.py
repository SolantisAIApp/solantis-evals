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
