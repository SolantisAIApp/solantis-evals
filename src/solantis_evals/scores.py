"""Scores one run from its labeled cells."""

import polars as pl

from solantis_evals.config import ThresholdsConfig

LABELS = [
    'correct',
    'incorrect',
    'missed',
    'fabricated',
    'correctly_unfilled',
    'changed',
]
# the count column of each label, in the order of LABELS
COUNT_COLUMNS = [
    'correct_count',
    'incorrect_count',
    'missed_count',
    'fabricated_count',
    'correctly_unfilled_count',
    'changed_count',
]


def count_cells(
    labeled_lf: pl.LazyFrame, input_lf: pl.LazyFrame, id_columns: list[str]
) -> pl.DataFrame:
    """Count each column's labels and its non-null input cells.

    Args:
        labeled_lf: One row per labeled cell, with its column and its label.
        input_lf: The test case's input.
        id_columns: The columns that together identify a row, which are not
            counted.

    Returns:
        One row per column, in the input's order, e.g.

            column  correct_count  incorrect_count  missed_count
            city    2              1                1
            size    0              0                0

            fabricated_count  correctly_unfilled_count  changed_count
            1                 0                         0
            0                 0                         1

            input_not_null_count
            1
            6
    """
    # all columns but the id columns
    value_columns = [
        name
        for name in input_lf.collect_schema().names()
        if name not in id_columns
    ]
    # count each column's non-null input cells, giving one row with one
    # count per column, then unpivot it to one row per column
    input_not_null_df = (
        input_lf.select(pl.col(value_columns).is_not_null().sum())
        .unpivot(variable_name='column', value_name='input_not_null_count')
        .collect()
    )
    # count how often each label occurs in each column, e.g. correct_count
    label_counts_df = (
        labeled_lf.group_by('column')
        .agg(
            (pl.col('label') == label).sum().alias(f'{label}_count')
            for label in LABELS
        )
        .collect()
    )
    # join each column's count of non-null input cells with its label
    # counts, a column without labeled cells gets 0 for every label
    counts_df = input_not_null_df.join(
        label_counts_df, on='column', how='left', maintain_order='left'
    )
    return counts_df.select(
        'column', pl.col(COUNT_COLUMNS).fill_null(0), 'input_not_null_count'
    )


def compute_scores(
    counts_df: pl.DataFrame, thresholds: ThresholdsConfig
) -> pl.DataFrame:
    """Compute the scores of each row of counts and whether it passes.

    Works on the counts of each column and on their sum over all columns,
    since the formulas are the same. Each score is a share of one group of
    cells:

        accuracy             correct / filled cells
        recall               correct / fillable cells
        fabrication          fabricated / cells that must stay empty
        non_destructiveness  1 - changed / non-null input cells

    A score is null when its group holds no cell, so there is nothing to
    measure, e.g. accuracy when no cell was filled. A null score counts as
    meeting its threshold. A system that fills nothing still fails, on
    recall, since every fillable cell is missed.

    Args:
        counts_df: A table with the count columns correct_count,
            incorrect_count, missed_count, fabricated_count,
            correctly_unfilled_count, changed_count and
            input_not_null_count. Scores are computed for each row. Pass one
            row per column to get the scores per column, or one row of
            totals to get the scores of the whole table.
        thresholds: The threshold of each score; None is not checked.

    Returns:
        A new table with the counts and the columns accuracy, recall,
        fabrication, non_destructiveness and passed, e.g.

            column  correct_count  ...  accuracy  recall  fabrication  passed
            city    2              ...  0.5       0.5     1.0          false
    """
    correct = pl.col('correct_count')
    incorrect = pl.col('incorrect_count')
    fabricated = pl.col('fabricated_count')
    # accuracy's denominator, the number of cells the system filled
    filled = correct + incorrect + fabricated
    # recall's denominator, the number of cells the ground truth has a
    # value for
    fillable = correct + incorrect + pl.col('missed_count')
    # fabrication's denominator, the number of cells the ground truth
    # leaves null
    must_stay_empty = fabricated + pl.col('correctly_unfilled_count')
    # non_destructiveness's denominator, the number of cells with a value
    # in the input
    input_not_null = pl.col('input_not_null_count')

    # compute accuracy, recall, fabrication and non_destructiveness for each
    # row of counts_df, so per column, or for the whole table when counts_df
    # holds the totals. A score with a denominator of 0 is undefined and set
    # to null, e.g. accuracy when no cell was filled
    scores_df = counts_df.with_columns(
        # the share of the filled cells that is correct
        pl.when(filled > 0).then(correct / filled).alias('accuracy'),
        # the share of the fillable cells that was filled correctly
        pl.when(fillable > 0).then(correct / fillable).alias('recall'),
        # the share of the cells that must stay empty that was filled
        pl.when(must_stay_empty > 0)
        .then(fabricated / must_stay_empty)
        .alias('fabrication'),
        # the share of the input's values that was left unchanged
        pl.when(input_not_null > 0)
        .then(1 - pl.col('changed_count') / input_not_null)
        .alias('non_destructiveness'),
    )

    # compare each of the four scores with its threshold from the config. A
    # threshold of None is not compared, and a null score meets its
    # threshold. passed is true for a row when all its comparisons hold
    passed = pl.lit(True)
    # accuracy is at least min_accuracy
    if thresholds.min_accuracy is not None:
        meets_min_accuracy = pl.col('accuracy') >= thresholds.min_accuracy
        passed = passed & meets_min_accuracy.fill_null(True)
    # recall is at least min_recall
    if thresholds.min_recall is not None:
        meets_min_recall = pl.col('recall') >= thresholds.min_recall
        passed = passed & meets_min_recall.fill_null(True)
    # fabrication is at most max_fabrication
    if thresholds.max_fabrication is not None:
        meets_max_fabrication = (
            pl.col('fabrication') <= thresholds.max_fabrication
        )
        passed = passed & meets_max_fabrication.fill_null(True)
    # non-destructiveness is at least min_non_destructiveness
    if thresholds.min_non_destructiveness is not None:
        meets_min_non_destructiveness = (
            pl.col('non_destructiveness') >= thresholds.min_non_destructiveness
        )
        passed = passed & meets_min_non_destructiveness.fill_null(True)

    # a new table with the counts, the scores and passed
    return scores_df.with_columns(passed.alias('passed'))


def score_run(
    labeled_lf: pl.LazyFrame,
    input_lf: pl.LazyFrame,
    id_columns: list[str],
    thresholds: ThresholdsConfig,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Score one run, for the whole table and per column.

    The scores of the whole table are computed from the counts summed over
    all columns, not averaged from the per-column scores, so each cell
    weighs the same.

    The run passes only when every column passes. A whole-table score can
    hide a column that was not filled at all, e.g. a column with 4% of the
    fillable cells, all missed, still leaves a recall of 0.96. The
    whole-table scores are reported, but do not decide whether the run
    passes.

    Args:
        labeled_lf: One row per labeled cell, with its column and its label.
        input_lf: The test case's input.
        id_columns: The columns that together identify a row, which are not
            scored.
        thresholds: The threshold of each score; None is not checked.

    Returns:
        Two tables. The first holds the scores of the whole table, in one
        row:

            correct_count  incorrect_count  missed_count  fabricated_count
            1929           0                0             0

            correctly_unfilled_count  changed_count  input_not_null_count
            148                       0              33203

            accuracy  recall  fabrication  non_destructiveness  passed
            1.0       1.0     0.0          1.0                  true

        The second holds the scores per column of the input, one row each:

            column    correct_count  ...  non_destructiveness  passed
            industry  472            ...  1.0                  true
            country   499            ...  1.0                  true
    """
    # count per column of the input how many of its cells are labeled
    # correct, incorrect, missed, fabricated, correctly_unfilled and
    # changed, and how many of its cells are not null in the input
    column_counts_df = count_cells(labeled_lf, input_lf, id_columns)
    # sum each of these counts over all columns, giving one row of counts
    # for the whole table
    total_counts_df = column_counts_df.select(pl.exclude('column').sum())
    # compute accuracy, recall, fabrication, non_destructiveness and passed
    # from the counts of each column
    columns_df = compute_scores(column_counts_df, thresholds)
    # compute the same scores from the counts of the whole table, with
    # passed true only when passed is true for every column
    run_df = compute_scores(total_counts_df, thresholds).with_columns(
        pl.lit(columns_df['passed'].all()).alias('passed')
    )
    return run_df, columns_df
