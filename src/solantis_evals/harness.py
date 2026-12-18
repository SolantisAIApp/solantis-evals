"""Evaluates the outputs of a system against test cases."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from tempfile import TemporaryDirectory
from typing import Any

import polars as pl

from solantis_evals.adapter import SystemOutput, import_adapter, run_adapter
from solantis_evals.compare_cells import (
    apply_accepted_answers,
    combine_tables,
    label_cells,
    read_accepted_answers,
)
from solantis_evals.config import EvalConfig, find_changed_settings
from solantis_evals.errors import ConfigError
from solantis_evals.load_tables import (
    load_tables,
    mark_missing,
    read_table,
    validate_table,
)
from solantis_evals.results import (
    RUN_RESULTS_FILENAME,
    TEST_CASE_RESULTS_FILENAME,
    is_local,
    read_evaluation_summary,
    read_run_results,
    write_evaluation_summary,
    write_run_results,
)
from solantis_evals.scores import score_run
from solantis_evals.validate_test_cases import (
    TestCase,
    file_exists,
    join_path,
    validate_test_case,
)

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
    on_run_started: Callable[[str, int], None] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame | None]:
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
        on_run_started: An optional callback passed by the caller, called
            when the run starts with the test case's path and the run's
            number.

    Returns:
        The run as one row, as saved in run.parquet, and its scores per
        column, as saved in columns.parquet, or None when the run was not
        scored.
    """
    # ============================================================
    #  RUN ADAPTER
    # ============================================================
    harness_started_at = datetime.now(UTC)
    # call the callback passed by the caller, with the run's start
    if on_run_started is not None:
        on_run_started(test_case.path, run_number)
    # the adapter writes into a local folder. Results in storage have none, so
    # it gets a temporary one, kept until the lazily read output is saved
    temporary_dir = (
        None
        if is_local(run_dir)
        else TemporaryDirectory(prefix='solantis-evals-')
    )
    output_dir = run_dir if temporary_dir is None else temporary_dir.name
    # run the adapter for one test case, giving the SystemOutput it
    # returned, or None and its errors
    adapter_run = run_adapter(adapter, test_case, output_dir)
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
    if temporary_dir is not None:
        temporary_dir.cleanup()
    return run_df, columns_df


@dataclass(frozen=True)
class EvalResult:
    """The result of a whole evaluation, every run of every test case.

    Attributes:
        evaluation_id: The evaluation's results folder name, e.g.
            '2026-11-28_0945_0.4.0'.
        evaluation_dir: That folder, local or a storage address.
        run_results_df: One row per test case run, the rows of all
            run.parquet files.
        column_results_df: One row per column of each scored test case
            run, the rows of all columns.parquet files; empty when no run
            was scored.
        test_cases_df: Per test case its runs, runs_passed, the mean of its
            runs' four scores, the median of their adapter_seconds,
            run_pass_rate and passed, as saved in test_cases.parquet.
        generalization_rate: The share of the test cases that passed.
        passed: True when generalization_rate reaches
            min_generalization_rate.
    """

    evaluation_id: str
    evaluation_dir: str
    run_results_df: pl.DataFrame
    column_results_df: pl.DataFrame
    test_cases_df: pl.DataFrame
    generalization_rate: float
    passed: bool


def shorten_test_case(path: str) -> str:
    """Shorten a test case's path to its last two folders.

    Args:
        path: The test case's path, e.g.
            's3://bucket/offline/test_cases/crm_accounts/v0'.

    Returns:
        Its name and version, e.g. 'crm_accounts/v0'.
    """
    folders = [part for part in path.split('/') if part not in ('', '.', '..')]
    name = '/'.join(folders[-2:])
    return name


def evaluate(
    config: EvalConfig,
    resume_dir: str | None = None,
    on_run_started: Callable[[str, int], None] | None = None,
    on_run_finished: Callable[[pl.DataFrame, int, int], None] | None = None,
) -> EvalResult:
    """Run every test case runs_per_test_case times and score the system.

    A test case run is what execute_run does: one adapter call on one test
    case, its table scored and its results saved.

    Args:
        config: The configuration.
        resume_dir: Only set to resume an interrupted evaluation: its
            folder, e.g. 'results/2026-11-28_1400_0.4.0'. None, the
            default, starts a new evaluation.
        on_run_started: An optional callback passed by the caller, called
            when each test case run starts with the test case's path and
            the run's number.
        on_run_finished: An optional callback passed by the caller, called
            when each test case run is saved with the run's row, the number
            of runs finished and the total.

    Returns:
        The evaluation's result.

    Raises:
        ConfigError: The adapter, a test case or its accepted answers can
            not be used. Raised before any run.
    """
    # ============================================================
    #  PREPARE TEST CASES
    # ============================================================
    # validate that the config lists at least one test case
    if not config.test_cases:
        raise ConfigError('test_cases is empty: list at least one test case')
    # validate that the adapter can be imported
    adapter = import_adapter(config.adapter)
    test_cases = []
    for path in config.test_cases:
        # validate the test case, load its input and ground truth, and
        # validate that they match
        test_case = validate_test_case(path)
        input_lf, truth_lf = load_tables(test_case, config.missing)
        # validate its accepted answers file, only if it has one
        if test_case.accepted_answers:
            read_accepted_answers(test_case.accepted_answers)
        test_cases.append((test_case, input_lf, truth_lf))
    # validate that no two test cases share a name and version, since their
    # runs would be saved in the same folders
    paths_by_name: dict[str, list[str]] = {}
    for test_case, _, _ in test_cases:
        name = shorten_test_case(test_case.path)
        paths_by_name.setdefault(name, []).append(test_case.path)
    shared_names = [
        f'{name}: {", ".join(paths)}'
        for name, paths in paths_by_name.items()
        if len(paths) > 1
    ]
    if shared_names:
        raise ConfigError(
            'test cases share a name and version, so their runs would be '
            'saved in the same folder: ' + '; '.join(shared_names)
        )

    # ============================================================
    #  START EVALUATION
    # ============================================================
    if resume_dir is None:
        started_at = datetime.now(UTC)
        # e.g. '2026-11-28_0945_0.4.0', or '2026-11-28_0945_unversioned'
        system_version = config.system_version or 'unversioned'
        evaluation_id = f'{started_at:%Y-%m-%d_%H%M}_{system_version}'
        evaluation_dir = join_path(config.results_dir, evaluation_id)
        # write evaluation.yaml with the config now, so a crashed evaluation
        # still records the config its runs used
        summary: dict[str, Any] = {
            'evaluation_id': evaluation_id,
            'harness_version': version('solantis-evals'),
            'system_version': config.system_version,
            'started_at': started_at.isoformat(),
            'finished_at': None,
            'config': config.model_dump(mode='json'),
            'result': None,
        }
        write_evaluation_summary(evaluation_dir, summary)
    else:
        # continue the evaluation in resume_dir, only if it was started
        # with the same config and the same harness version, so its saved
        # and its new runs are scored the same way
        summary = read_evaluation_summary(resume_dir)
        # the settings that differ between the saved config and the current
        # one; empty when none differs
        differences = find_changed_settings(summary['config'], config)
        if summary['harness_version'] != version('solantis-evals'):
            differences.append(
                f'harness_version: {summary["harness_version"]} in the '
                f'evaluation, {version("solantis-evals")} now'
            )
        if differences:
            raise ConfigError(
                f'can not resume {resume_dir}: ' + '; '.join(differences)
            )
        # keep the saved evaluation's id and folder, so the remaining runs
        # are saved next to the saved ones and its evaluation.yaml is
        # completed at the end
        evaluation_id = summary['evaluation_id']
        evaluation_dir = resume_dir

    # ============================================================
    #  RUN TEST CASES
    # ============================================================
    # list every test case run: its test case, the loaded tables, run
    # number and folder
    test_case_runs = []
    for test_case, input_lf, truth_lf in test_cases:
        test_case_name = shorten_test_case(test_case.path)
        for run_number in range(1, config.runs_per_test_case + 1):
            # e.g. <evaluation_dir>/runs/crm/v0/run_1
            run_dir = join_path(
                evaluation_dir, f'runs/{test_case_name}/run_{run_number}'
            )
            test_case_runs.append(
                (test_case, input_lf, truth_lf, run_number, run_dir)
            )
    run_result_dfs = []
    column_result_dfs = []
    # the number of runs of the evaluation, saved ones included
    total_runs = len(test_case_runs)
    # only when resuming: a test case run with a run.parquet in its folder
    # is saved, so its results are read back; every other run still has to
    # run, e.g. one that crashed before its run.parquet was written
    if resume_dir is not None:
        remaining_test_case_runs = []
        for test_case_run in test_case_runs:
            # the run's folder, the last item of its entry
            run_dir = test_case_run[4]
            if file_exists(join_path(run_dir, RUN_RESULTS_FILENAME)):
                # saved: add its results as if it had just run
                run_result_df, column_result_df = read_run_results(run_dir)
                run_result_dfs.append(run_result_df)
                if column_result_df is not None:
                    column_result_dfs.append(column_result_df)
                # call the callback passed by the caller, with the saved run
                if on_run_finished is not None:
                    on_run_finished(
                        run_result_df, len(run_result_dfs), total_runs
                    )
            else:
                # not saved: it still has to run
                remaining_test_case_runs.append(test_case_run)
        # run only the remaining test case runs below
        test_case_runs = remaining_test_case_runs
    # execute the test case runs, max_parallel_runs at a time
    with ThreadPoolExecutor(max_workers=config.max_parallel_runs) as pool:
        futures = [
            pool.submit(
                execute_run,
                test_case=test_case,
                input_lf=input_lf,
                truth_lf=truth_lf,
                run_number=run_number,
                adapter=adapter,
                run_dir=run_dir,
                evaluation_id=evaluation_id,
                config=config,
                on_run_started=on_run_started,
            )
            for test_case, input_lf, truth_lf, run_number, run_dir in (
                test_case_runs
            )
        ]
        # collect each run's result row and per-column scores as its run
        # finishes; a run that was not scored has no per-column scores
        for future in as_completed(futures):
            run_result_df, column_result_df = future.result()
            run_result_dfs.append(run_result_df)
            if column_result_df is not None:
                column_result_dfs.append(column_result_df)
            # call the callback passed by the caller, with the finished run
            if on_run_finished is not None:
                on_run_finished(run_result_df, len(run_result_dfs), total_runs)

    # ============================================================
    #  COMPUTE PASS RATES
    # ============================================================
    # stack the runs' result rows into one table, by test case and run
    # number
    run_results_df = pl.concat(run_result_dfs, how='diagonal_relaxed').sort(
        'test_case', 'run_number'
    )
    # stack the runs' per-column scores the same way; empty when no run was
    # scored
    column_results_df = (
        pl.concat(column_result_dfs).sort(
            'test_case', 'run_number', maintain_order=True
        )
        if column_result_dfs
        else pl.DataFrame()
    )
    # aggregate the run results into one row per test case
    test_cases_df = (
        run_results_df.group_by('test_case')
        .agg(
            # the number of runs of the test case
            pl.len().alias('runs'),
            # the number of those runs that passed
            pl.col('passed').sum().alias('runs_passed'),
            # the mean of the runs' scores, a typical run's score; runs that
            # could not be scored have null scores and are left out
            pl.col('accuracy').mean().alias('mean_accuracy'),
            pl.col('recall').mean().alias('mean_recall'),
            pl.col('fabrication').mean().alias('mean_fabrication'),
            pl.col('non_destructiveness')
            .mean()
            .alias('mean_non_destructiveness'),
            # the median of the runs' adapter times, so one slow run does
            # not distort it
            pl.col('adapter_seconds').median().alias('median_adapter_seconds'),
        )
        .sort('test_case')
        # the run pass rate, the share of the test case's runs that passed
        .with_columns(
            (pl.col('runs_passed') / pl.col('runs')).alias('run_pass_rate')
        )
        # the test case passes when its run pass rate reaches
        # min_run_pass_rate, e.g. 0.67 for 2 of 3 runs fails the default 0.9
        .with_columns(
            (pl.col('run_pass_rate') >= config.min_run_pass_rate).alias(
                'passed'
            )
        )
        # the evaluation's id as the first column, to join with the runs
        .select(pl.lit(evaluation_id).alias('evaluation_id'), pl.all())
    )
    # the generalization rate, the share of the test cases that passed;
    # the evaluation passes when it reaches min_generalization_rate, e.g.
    # 1 of 2 test cases gives 0.5, which fails the default 1.0
    test_cases_passed = int(test_cases_df['passed'].sum())
    generalization_rate = test_cases_passed / test_cases_df.height
    passed = generalization_rate >= config.min_generalization_rate

    # ============================================================
    #  SAVE EVALUATION RESULTS — into evaluation_dir
    # ============================================================
    # write the per test case results to test_cases.parquet in evaluation_dir
    test_cases_df.lazy().sink_parquet(
        join_path(evaluation_dir, TEST_CASE_RESULTS_FILENAME)
    )
    # add the finish time and the evaluation's result to the summary, and
    # rewrite evaluation.yaml in evaluation_dir with it
    summary['finished_at'] = datetime.now(UTC).isoformat()
    summary['result'] = {
        'test_cases': test_cases_df.height,
        'test_cases_passed': test_cases_passed,
        'generalization_rate': generalization_rate,
        'passed': passed,
    }
    write_evaluation_summary(evaluation_dir, summary)
    return EvalResult(
        evaluation_id,
        evaluation_dir,
        run_results_df,
        column_results_df,
        test_cases_df,
        generalization_rate,
        passed,
    )
