"""The solantis-evals command."""

import argparse
import sys
from io import TextIOWrapper
from pathlib import Path

import polars as pl
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.theme import Theme

from solantis_evals.config import ThresholdsConfig, load_config
from solantis_evals.errors import ConfigError
from solantis_evals.harness import EvalResult, evaluate

# the config file read when no --config is given, in the current folder
DEFAULT_CONFIG_FILE = 'solantis-evals.yaml'
# the Solantis brand violet, the progress bar's color
SOLANTIS_VIOLET = '#8b74e8'
# the columns of the failed checks table, one row per failed check, e.g.
# positions/v0, 3, unit_price, recall, 0.000, min 0.70
FAILED_CHECK_SCHEMA = pl.Schema(
    {
        'Test case': pl.String(),
        'Run': pl.Int64(),
        'Column': pl.String(),
        'Check': pl.String(),
        'Value': pl.String(),
        'Threshold': pl.String(),
    }
)
# the first two of those columns, which test case run a row is about: the
# test case's last two folders and the run's number, e.g. test_case
# 's3://bucket/test_cases/positions/v0' and run_number 3 become
# Test case 'positions/v0' and Run 3
TEST_CASE_AND_RUN_COLUMNS = [
    pl.col('test_case')
    .str.split('/')
    .list.slice(-2)
    .list.join('/')
    .alias('Test case'),
    pl.col('run_number').alias('Run'),
]


def shorten_test_case(path: str) -> str:
    """Shorten a test case's path to its last two folders, for the terminal.

    Args:
        path: The test case's path, e.g.
            's3://bucket/offline/test_cases/crm_accounts/v0'.

    Returns:
        Its last two folders, e.g. 'crm_accounts/v0'.
    """
    return '/'.join(path.rstrip('/').split('/')[-2:])


def format_status(passed: bool) -> str:
    """Format whether a run, a test case or the evaluation passed.

    Args:
        passed: Whether it passed.

    Returns:
        '✅ PASSED' or '❌ FAILED', or only the word when the terminal does
        not use UTF-8, since printing an emoji there fails.
    """
    status = 'PASSED' if passed else 'FAILED'
    # the encoding the output is written in, e.g. 'utf-8'
    encoding = (sys.stdout.encoding or '').lower()
    if encoding not in ('utf-8', 'utf8'):
        return status
    return f'✅ {status}' if passed else f'❌ {status}'


class RunProgress:
    """The evaluation's progress: a live bar, with a line above it per run.

    Its on_run_started and on_run_finished are the callbacks passed to
    evaluate. The bar shows the runs finished, how many passed and failed,
    and the time elapsed, e.g.

        ⠋ Evaluating ━━━━━━╺━━━━━━ 3/6 runs  ✅ PASSED 2  ❌ FAILED 1  0:07:12
    """

    def __init__(self, total_runs: int) -> None:
        """Set up the bar, not yet shown.

        Args:
            total_runs: The number of test case runs of the evaluation.
        """
        # the bar's parts, left to right: a spinner, its title, the bar,
        # the runs finished of all runs, the passed and failed counts, and
        # the time elapsed; the spinner and the bar in the Solantis violet
        self.progress = Progress(
            SpinnerColumn(style=SOLANTIS_VIOLET),
            TextColumn('Evaluating'),
            BarColumn(
                complete_style=SOLANTIS_VIOLET, finished_style=SOLANTIS_VIOLET
            ),
            MofNCompleteColumn(),
            TextColumn('runs  {task.fields[counts]}'),
            TimeElapsedColumn(),
            # the elapsed time in the terminal's normal color, not yellow
            console=Console(theme=Theme({'progress.elapsed': 'default'})),
        )
        # the bar's one task, the evaluation, with its counts empty at first
        self.task_id = self.progress.add_task(
            'evaluating', total=total_runs, counts=''
        )
        self.runs_passed = 0
        self.runs_failed = 0

    def on_run_started(self, test_case_path: str, run_number: int) -> None:
        """Print, above the bar, that a test case run started.

        Args:
            test_case_path: The test case's path.
            run_number: The run's number within the test case, from 1.

        Returns:
            Nothing; prints e.g. 'crm_accounts/v0  run 1  started'.
        """
        # markup=False prints the text as it is, without rich's formatting
        self.progress.console.print(
            f'{shorten_test_case(test_case_path)}  run {run_number}  started',
            markup=False,
            highlight=False,
        )

    def on_run_finished(
        self, run_result_df: pl.DataFrame, finished: int, total: int
    ) -> None:
        """Print, above the bar, that a test case run finished; move the bar.

        Args:
            run_result_df: The run's result row.
            finished: The number of runs finished so far.
            total: The number of runs of the evaluation.

        Returns:
            Nothing; prints e.g.
            '[5/6]  crm_accounts/v0  run 3  ✅ PASSED  212s'.
        """
        run = run_result_df.row(0, named=True)
        line = (
            f'[{finished}/{total}]  {shorten_test_case(run["test_case"])}  '
            f'run {run["run_number"]}  {format_status(run["passed"])}  '
            f'{run["adapter_seconds"]:.0f}s'
        )
        # a run that could not be scored also shows its first error
        if run['errors']:
            line += f'  {run["errors"][0]}'
        self.progress.console.print(line, markup=False, highlight=False)
        # count the run as passed or failed
        if run['passed']:
            self.runs_passed += 1
        else:
            self.runs_failed += 1
        # move the bar, and show the counts, passed in green, failed in red
        self.progress.update(
            self.task_id,
            completed=finished,
            counts=(
                f'[green]{format_status(True)} {self.runs_passed}[/]  '
                f'[red]{format_status(False)} {self.runs_failed}[/]'
            ),
        )


def print_test_cases(result: EvalResult) -> None:
    """Print the evaluation's test cases as a table, one line per test case.

    Args:
        result: The evaluation's result.

    Returns:
        Nothing; prints e.g.

            Test case        Runs passed  Accuracy  Recall  ...  Time  Status
            crm_accounts/v0  3 of 3       1.000     1.000   ...  221s  ✅ PASSED
    """
    # select the columns of test_cases_df the table shows
    selected_df = result.test_cases_df.select(
        'test_case',
        'runs_passed',
        'runs',
        'mean_accuracy',
        'mean_recall',
        'mean_fabrication',
        'mean_non_destructiveness',
        'median_adapter_seconds',
        'passed',
    )
    # transform them into the table's columns, named by their titles
    test_cases_log_df = selected_df.select(
        # the test case's last two folders, e.g. crm_accounts/v0
        pl.col('test_case')
        .str.split('/')
        .list.slice(-2)
        .list.join('/')
        .alias('Test case'),
        # e.g. 2 of 3
        pl.format('{} of {}', 'runs_passed', 'runs').alias('Runs passed'),
        pl.col('mean_accuracy').alias('Accuracy'),
        pl.col('mean_recall').alias('Recall'),
        pl.col('mean_fabrication').alias('Fabrication'),
        pl.col('mean_non_destructiveness').alias('Non-destructiveness'),
        # the median time in whole seconds, e.g. 221s
        pl.format(
            '{}s', pl.col('median_adapter_seconds').round(0).cast(pl.Int64)
        ).alias('Time'),
        # true becomes ✅ PASSED and false ❌ FAILED, as text
        pl.col('passed')
        .replace_strict(
            {True: format_status(True), False: format_status(False)},
            return_dtype=pl.String,
        )
        .alias('Status'),
    )
    print_table(test_cases_log_df)


def list_failed_scores(
    column_results_df: pl.DataFrame, thresholds: ThresholdsConfig
) -> pl.DataFrame:
    """List the scores of the runs' columns that break their threshold.

    Args:
        column_results_df: The evaluation's per-column scores, one row per
            column of each scored run; empty when no run was scored.
        thresholds: The thresholds from the config.

    Returns:
        One row per failed score, in FAILED_CHECK_SCHEMA, e.g.
        positions/v0, 3, unit_price, recall, 0.000, min 0.70.
    """
    if column_results_df.is_empty():
        return pl.DataFrame(schema=FAILED_CHECK_SCHEMA)
    # the thresholds as a table, one row per score: its name, whether its
    # threshold is a minimum or a maximum, and the threshold; a threshold
    # of None is not checked and left out
    thresholds_df = pl.DataFrame(
        [
            ('accuracy', 'min', thresholds.min_accuracy),
            ('recall', 'min', thresholds.min_recall),
            ('fabrication', 'max', thresholds.max_fabrication),
            ('non_destructiveness', 'min', thresholds.min_non_destructiveness),
        ],
        schema={
            'check': pl.String,
            'bound': pl.String,
            'threshold': pl.Float64,
        },
        orient='row',
    ).drop_nulls('threshold')
    # a score breaks a minimum when below it, a maximum when above it
    breaks_min = (pl.col('bound') == 'min') & (
        pl.col('score') < pl.col('threshold')
    )
    breaks_max = (pl.col('bound') == 'max') & (
        pl.col('score') > pl.col('threshold')
    )
    return (
        # keep the failing columns of the scored runs
        column_results_df.filter(~pl.col('passed'))
        # turn each column's scores into rows, one per score
        .unpivot(
            index=['test_case', 'run_number', 'column'],
            on=thresholds_df['check'].to_list(),
            variable_name='check',
            value_name='score',
        )
        # add each score's bound and threshold
        .join(thresholds_df, on='check')
        # keep the scores that break their threshold; a null score never
        # does
        .filter(breaks_min | breaks_max)
        # the table's columns, e.g. recall, 0.681, min 0.70
        .select(
            *TEST_CASE_AND_RUN_COLUMNS,
            pl.col('column').alias('Column'),
            pl.col('check').alias('Check'),
            pl.col('score')
            .cast(pl.Decimal(10, 3))
            .cast(pl.String)
            .alias('Value'),
            pl.format(
                '{} {}',
                'bound',
                pl.col('threshold').cast(pl.Decimal(10, 2)).cast(pl.String),
            ).alias('Threshold'),
        )
    )


def list_run_errors(run_results_df: pl.DataFrame) -> pl.DataFrame:
    """List the errors of the runs that could not be scored.

    Args:
        run_results_df: The evaluation's runs, one row each.

    Returns:
        One row per error, in FAILED_CHECK_SCHEMA, Column and Threshold
        empty, e.g. positions/v0, 2, error, 4990 rows, the input has 5040.
    """
    return (
        # keep the runs with at least one error
        run_results_df.filter(pl.col('errors').list.len() > 0)
        # turn each error of a run's list into its own row
        .explode('errors', empty_as_null=True)
        # the table's columns, Column and Threshold empty
        .select(
            *TEST_CASE_AND_RUN_COLUMNS,
            pl.lit(None, pl.String).alias('Column'),
            pl.lit('error').alias('Check'),
            pl.col('errors').alias('Value'),
            pl.lit(None, pl.String).alias('Threshold'),
        )
    )


def list_slow_runs(
    run_results_df: pl.DataFrame, max_seconds: float | None
) -> pl.DataFrame:
    """List the runs whose adapter call took longer than max_time_seconds.

    Args:
        run_results_df: The evaluation's runs, one row each.
        max_seconds: The config's max_time_seconds; None is not checked.

    Returns:
        One row per slow run, in FAILED_CHECK_SCHEMA, Column empty, e.g.
        positions/v0, 1, time, 301s, max 240s.
    """
    if max_seconds is None:
        return pl.DataFrame(schema=FAILED_CHECK_SCHEMA)
    return (
        # keep the runs over max_time_seconds
        run_results_df.filter(pl.col('adapter_seconds') > max_seconds)
        # the table's columns, Column empty
        .select(
            *TEST_CASE_AND_RUN_COLUMNS,
            pl.lit(None, pl.String).alias('Column'),
            pl.lit('time').alias('Check'),
            pl.format(
                '{}s', pl.col('adapter_seconds').round(0).cast(pl.Int64)
            ).alias('Value'),
            pl.lit(f'max {max_seconds:.0f}s').alias('Threshold'),
        )
    )


def print_failed_checks(
    result: EvalResult, thresholds: ThresholdsConfig
) -> None:
    """Print a table with one row per failed check of a test case run.

    Args:
        result: The evaluation's result.
        thresholds: The thresholds from the config.

    Returns:
        Nothing; prints e.g.

            | Test case    | Run | Column     | Check  | Value | Threshold |
            | positions/v0 | 3   | unit_price | recall | 0.000 | min 0.70  |
    """
    # stack the three kinds of failed checks into one table, by test case
    # and run; empty cells print as blank
    failed_checks_log_df = (
        pl.concat(
            [
                list_failed_scores(result.column_results_df, thresholds),
                list_run_errors(result.run_results_df),
                list_slow_runs(
                    result.run_results_df, thresholds.max_time_seconds
                ),
            ]
        )
        .sort('Test case', 'Run', maintain_order=True)
        .fill_null('')
    )
    # print it only when a check failed
    if not failed_checks_log_df.is_empty():
        print_table(failed_checks_log_df)


def print_verdict(result: EvalResult, min_generalization_rate: float) -> None:
    """Print whether the evaluation passed, and where its results are.

    Args:
        result: The evaluation's result.
        min_generalization_rate: The config's min_generalization_rate.

    Returns:
        Nothing; prints a one-row table, e.g.

            | Test cases passed | Generalization rate | ... | Status    |
            | 1 of 2            | 0.500               | ... | ❌ FAILED |
    """
    test_cases_passed = int(result.test_cases_df['passed'].sum())
    # the evaluation's result as one row, from the result and the config
    verdict_log_df = pl.DataFrame(
        {
            'Test cases passed': [
                f'{test_cases_passed} of {result.test_cases_df.height}'
            ],
            'Generalization rate': [result.generalization_rate],
            'Min generalization rate': [min_generalization_rate],
            'Status': [format_status(result.passed)],
        }
    )
    print_table(verdict_log_df)
    # the results folder as its own line, so a long path is never cut and
    # is easy to copy, e.g. for --resume
    print(f'\nResults: {result.evaluation_dir}')


def print_table(log_df: pl.DataFrame) -> None:
    """Print a table to the terminal as a Markdown table.

    Markdown tables are plain ASCII, so they show in every terminal, and as
    a table when pasted e.g. into GitHub.

    Args:
        log_df: The table, its column names as the titles.

    Returns:
        Nothing; prints the table after a blank line, without column types
        or row count, numbers with three decimals.
    """
    with pl.Config(
        tbl_formatting='ASCII_MARKDOWN',
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
        tbl_hide_dtype_separator=True,
        tbl_cell_alignment='LEFT',
        float_precision=3,
        tbl_width_chars=200,
        fmt_str_lengths=80,
    ):
        print(f'\n{log_df}')


def main(argv: list[str] | None = None) -> int:
    """Run the solantis-evals command.

    Args:
        argv: The command's arguments, e.g. ['evaluate', '--config',
            'config.yaml']; None reads them from the command line.

    Returns:
        The exit code: 0 when the evaluation passed, 1 when it failed, 2
        when the config, the adapter or a test case can not be used.
    """
    # print a character the terminal can not show as ?, instead of failing,
    # e.g. a column name with an accent in a terminal that is not UTF-8
    if isinstance(sys.stdout, TextIOWrapper):
        sys.stdout.reconfigure(errors='replace')

    # ============================================================
    #  READ ARGUMENTS
    # ============================================================
    # the command, its subcommands and their help, shown with --help
    parser = argparse.ArgumentParser(
        prog='solantis-evals',
        description=(
            'Evaluate a system that fills missing values in tables, '
            'against test cases with a known ground truth.'
        ),
    )
    commands = parser.add_subparsers(dest='command', required=True)
    evaluate_parser = commands.add_parser(
        'evaluate',
        help='run the system on every test case and score it',
        description=(
            'Run the system through its adapter on every test case, as many '
            'times as the config setting runs_per_test_case says, score '
            'each output against the ground truth, and save the results to '
            'the config setting results_dir.'
        ),
    )
    evaluate_parser.add_argument(
        '--config',
        default=DEFAULT_CONFIG_FILE,
        help=(
            'a YAML file with the settings that differ from the defaults, '
            'at least adapter and test_cases (default: '
            f'{DEFAULT_CONFIG_FILE} in the current folder)'
        ),
    )
    evaluate_parser.add_argument(
        '--resume',
        metavar='EVALUATION_DIR',
        help=(
            'continue an interrupted evaluation in its results folder, e.g. '
            'results/2026-11-28_1400_0.4.0, running only the runs not saved '
            'yet; the config must match the one it started with'
        ),
    )
    args = parser.parse_args(argv)

    # ============================================================
    #  RUN EVALUATION
    # ============================================================
    try:
        # a missing config file stops the command, naming both ways to
        # give one
        if not Path(args.config).exists():
            raise ConfigError(
                f'no config found at {args.config}: create '
                f'{DEFAULT_CONFIG_FILE} or pass --config'
            )
        config = load_config(args.config)
        # what is about to run, as a one-row table
        print_table(
            pl.DataFrame(
                {
                    'Adapter': [config.adapter],
                    'Test cases': [len(config.test_cases)],
                    'Runs per test case': [config.runs_per_test_case],
                    'Parallel runs': [config.max_parallel_runs],
                }
            )
        )
        # run it with the progress bar showing, a line above it when each
        # run starts and finishes
        run_progress = RunProgress(
            len(config.test_cases) * config.runs_per_test_case
        )
        with run_progress.progress:
            result = evaluate(
                config,
                resume_dir=args.resume,
                on_run_started=run_progress.on_run_started,
                on_run_finished=run_progress.on_run_finished,
            )
    # a config, adapter or test case that can not be used stops the command
    # before any run, with exit code 2
    except ConfigError as error:
        print(f'error: {error}', file=sys.stderr)
        return 2

    # ============================================================
    #  PRINT RESULTS
    # ============================================================
    print_test_cases(result)
    print_failed_checks(result, config.thresholds)
    print_verdict(result, config.min_generalization_rate)
    return 0 if result.passed else 1
