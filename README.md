# solantis-evals

Evaluates systems that fill missing values in tabular data against a known
ground truth.

It runs a system on a set of test cases, compares what the system filled with
what is true, cell by cell, and measures how long each run took. Every score
has a threshold, and every threshold is configurable. It works for any system
that takes a table with gaps and returns the same table with some of them
filled, whether an AI agent, a rule-based pipeline or a statistical imputer.

## Installation

```bash
pip install "solantis-evals @ git+https://github.com/SolantisAIApp/solantis-evals.git"
```

For test cases in cloud storage, add the matching extra, `s3`, `gcs` or
`azure`, e.g. for Amazon S3:

```bash
pip install "solantis-evals[s3] @ git+https://github.com/SolantisAIApp/solantis-evals.git"
```

### Storage access

Test cases and results can be local or in cloud storage. solantis-evals
handles no credentials itself: it uses each cloud's standard credential
chain, so whatever gives your terminal or server access to a bucket gives
solantis-evals access too.

| Storage | Credentials, first match wins |
| --- | --- |
| Amazon S3 | `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, a profile set with `AWS_PROFILE` (SSO logins included), or the role of the machine, e.g. an ECS task role |
| Google Cloud Storage | `gcloud auth application-default login`, or `GOOGLE_APPLICATION_CREDENTIALS` pointing to a service account key |
| Azure Blob Storage | `az login`, or the storage account's environment variables |

The credentials need read access to the test cases, and read, write and
list access to the results folder; list is used to resume an evaluation.
For example, on S3:

```json
{
  "Effect": "Allow",
  "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket"],
  "Resource": [
    "arn:aws:s3:::my-bucket",
    "arn:aws:s3:::my-bucket/evals/*"
  ]
}
```

## Test cases

A test case is one folder. It holds the table the system gets, the ground
truth, any source tables, any accepted answers, and a `test_case.yaml` that
names them:

```text
test_cases/medicines/
    test_case.yaml
    medicines.csv                 input: the table with its gaps
    medicines_truth.csv           ground truth
    drug_register.parquet         source table
    accepted_answers.json         cells with several correct values
```

`test_case.yaml`:

```yaml
input: medicines.csv
truth: medicines_truth.csv
id_columns: [medicine_id]
sources: [drug_register.parquet]          # optional
accepted_answers: accepted_answers.json   # optional
```

The fields of `test_case.yaml`:

| Field | Required | What it is |
| --- | --- | --- |
| `input` | yes | The table given to the system, with its missing cells |
| `truth` | yes | The same table with every value that can be known filled in, and empty where a cell cannot be known and must stay empty |
| `id_columns` | yes | The columns that together identify a row, see below |
| `sources` | no | For systems that fill from other tables: the source tables given to the system with the input |
| `accepted_answers` | no | Cells with several correct values, see below |

Tables, the input, the ground truth, the sources and the system's output,
are `.csv` or `.parquet` files. Paths in `test_case.yaml` are relative to the
test case folder, or storage addresses starting with `s3://`, `gs://` or
`az://`. Input, ground truth and output must have the same columns.

### Id columns

`id_columns` names the columns whose values together identify a row, e.g.
`[order_id]` or `[account_id, snapshot_date]`. They must:

- hold a value in every row of the input,
- be the same in the input, the ground truth and the system's output of one
  test case, and
- identify each row once, except for rows that are identical in every column.

If your table has no such columns, write `id_columns: []`. The input, the
ground truth and the output of one test case must then have the same rows in
the same order.

### Accepted answers

Some cells have several correct values. Ibuprofen, for example, is sold under
the brand names Advil, Motrin and Nurofen, so a `brand_name` cell for it is
correct with any of the three. `accepted_answers.json` lists such cells, one
entry per cell:

```json
[
  {"row": 12, "column": "brand_name", "values": ["Advil", "Motrin", "Nurofen"]},
  {"row": 30, "column": "brand_name", "values": ["Tylenol", "Panadol"]}
]
```

The fields of each entry in `accepted_answers.json`:

| Field | What it is |
| --- | --- |
| `row` | The row's position in the table, counting from 0 |
| `column` | The column's name |
| `values` | Every value that is correct for this cell |

For a cell listed here, a filled value is correct when it is one of `values`.
Every other cell is compared with the ground truth only.

## What counts as missing

A cell is missing when it has no value, or when its text is empty or holds
only spaces. If your data marks gaps with other text, such as `N/A` or `-`,
add it in the configuration.

## What it counts

Every cell falls into exactly one group.

| Cell in the input | Ground truth | Output | Label |
| --- | --- | --- | --- |
| Missing | Has a value | A correct value | `correct` |
| Missing | Has a value | Another value | `incorrect` |
| Missing | Has a value | Empty | `missed` |
| Missing | Empty | Has a value | `fabricated` |
| Missing | Empty | Empty | `correctly_unfilled` |
| Has a value | | The same value | no label, kept |
| Has a value | | Changed or emptied | `changed` |

Two values match when their text is the same without surrounding spaces, or
when both are numbers that are equal up to one millionth. Text is
case-sensitive.

## Scores of one run

The scores of one run, reported for the whole table and for each column,
with their default thresholds:

| Score | Formula | Question it answers | Default threshold |
| --- | --- | --- | --- |
| Accuracy | `correct` / (`correct` + `incorrect` + `fabricated`) | Can the filled values be trusted? | At least 85% |
| Recall | `correct` / (`correct` + `incorrect` + `missed`) | How much of what could be filled was filled? | At least 70% |
| Fabrication | `fabricated` / (`fabricated` + `correctly_unfilled`) | Did the system invent values that do not exist? | 0% |
| Non-destructiveness | 1 − `changed` / cells with a value in the input | Did the system leave the given data alone? | 100% |
| Time | Seconds from handing the input to the system until its output is returned | Does a run finish in a time users accept? | At most 240 seconds |

A run passes when every column meets every threshold and the run's time stays within
`max_time_seconds`.

## Scores across runs

A system built on AI models rarely returns the same output twice, so a single
run can pass by chance. Each test case is therefore run several times, 3 by
default. The scores across runs, with their default thresholds:

| Score | Formula | Question it answers | Default threshold |
| --- | --- | --- | --- |
| Run pass rate | Runs that pass / runs of the test case | Does the system pass reliably, or by chance? | At least 90% |
| Generalization rate | Test cases that pass / test cases | Does the system work across different test cases? | 100% |

A test case passes when its run pass rate meets the threshold. When its runs
disagree, some passing and some not, raise the number of runs,
e.g. to 10, and rerun only those test cases. The generalization rate only
shows that a system generalizes when the test cases differ from each other,
e.g. in their kind of data, their size and how their gaps can be filled.

## Connecting your system

solantis-evals invokes the system under test through an adapter function,
referenced by the `adapter` field of the configuration (see below). The
adapter is the integration boundary: solantis-evals depends only on its
signature, not on the system behind it.
The adapter may have any name; it takes the arguments below and returns a
`SystemOutput`.

```python
# my_system.py
from solantis_evals import SystemOutput


def fill_table(
    input_path: str, source_paths: list[str], output_dir: str
) -> SystemOutput:
    # run your system on the input table and its sources, and write the
    # filled table into output_dir
    ...
    return SystemOutput(output_path=f'{output_dir}/filled.csv')
```

The adapter's arguments:

| Argument | What it is |
| --- | --- |
| `input_path` | The test case's input table, the table with the gaps |
| `source_paths` | The test case's source tables, which the system may use to fill the gaps |
| `output_dir` | An empty local folder for this run, to write the filled table into |

`input_path` and `source_paths` are local paths for a local test case and
storage addresses such as `s3://…` for a test case in storage.

`output_dir` is the run's results folder when `results_dir` is local. When
`results_dir` is in storage, it is a temporary folder that is deleted once the
run's results are saved, so keep `save_outputs` on if the adapter writes its
table there.

The fields of the `SystemOutput` it returns:

| Field | What it is |
| --- | --- |
| `output_path` | The filled table, `.csv` or `.parquet`. Required. |
| `metadata` | Any other values your system wants recorded with the run, as text or numbers. Optional. |

The `adapter` field is required and holds an object reference,
`module:function`:

```yaml
adapter: my_system:fill_table
```

- `module` is the module's import path, with dots for packages, e.g.
  `my_package.adapters`. It must be importable from the folder the command
  runs in, or installed.
- `function` is the name of a function defined at the top level of that
  module.

The reference is checked when the configuration loads, and the import
before the first run, so a wrong reference stops the evaluation before
any run.

solantis-evals calls it once per run, measures how long each call takes and
scores the returned table. A function that raises an exception fails that
run, with the exception's message as its error, and the evaluation goes on.

### Metadata

`metadata` holds values solantis-evals does not evaluate, such as your
system's own id for the run or what the run cost. Each key becomes a column
of the run's `run.parquet`, next to its scores, named with the prefix
`adapter_metadata_`, e.g. `adapter_metadata_cost_usd`:

```python
return SystemOutput(
    output_path=f'{output_dir}/filled.csv',
    metadata={'run_id': 'a41c9e07', 'cost_usd': 1.42},
)
```

The run's `run.parquet`:

| test_case | run_number | adapter_seconds | accuracy | recall | ... | passed | adapter_metadata_run_id | adapter_metadata_cost_usd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test_cases/medicines | 1 | 212 | 0.97 | 0.91 | ... | true | a41c9e07 | 1.42 |

## Configuration

Every setting has a default, listed and explained in
[`default_config.yaml`](src/solantis_evals/default_config.yaml): what counts
as missing, the thresholds, the number of runs, the pass rates, the test
cases, the results folder and the system version. The default thresholds are
the ones Solantis uses. To change settings, write a YAML file with only the
settings you change; everything else keeps its default:

```yaml
adapter: my_system:fill_table
thresholds:
  min_recall: 0.8
  max_time_seconds: 600
runs_per_test_case: 10
max_parallel_runs: 4
test_cases:
  - test_cases/medicines
  - s3://my-bucket/test_cases/invoices
results_dir: s3://my-bucket/evals/results
system_version: 1.2.0
```

The settings that control how runs execute and where results go:

| Setting | Default | What it sets |
| --- | --- | --- |
| `runs_per_test_case` | `3` | The number of runs per test case |
| `max_parallel_runs` | `2` | The maximum number of runs executed concurrently. Raise it as far as your system's rate limits and costs allow; `1` runs them sequentially. |
| `results_dir` | `results` | Where results are written: a local folder, relative to the working directory, or a storage address, see Storage access |
| `save_outputs` | `true` | `true` saves each scored output table as `output.parquet` in its run's results folder. `false` saves only `output_path`, the address the adapter returned. Keep it `true` when `results_dir` is in storage and the adapter writes into `output_dir`, which is then deleted after the run. |

## Usage

```bash
solantis-evals evaluate                       # reads solantis-evals.yaml
solantis-evals evaluate --config evals.yaml   # reads another file
solantis-evals evaluate --resume results/2026-11-28_0945_1.2.0
```

`--resume` continues an interrupted evaluation in its results folder: it
keeps the runs that finished and runs only the rest. It stops if the config
differs from the one the evaluation started with, apart from
`max_parallel_runs` and `results_dir`.

The config, the adapter and every test case are validated before the first
run. The command then shows each run as it starts and finishes, and ends
with a summary, e.g.:

```text
| Test case  | Runs passed | Accuracy | Recall | Fabrication | Non-destructiveness | Time | Status    |
|------------|-------------|----------|--------|-------------|---------------------|------|-----------|
| cases/bad  | 0 of 2      | null     | 0.000  | null        | 1.000               | 1s   | ❌ FAILED |
| cases/good | 2 of 2      | 1.000    | 1.000  | null        | 1.000               | 1s   | ✅ PASSED |
```

The command's exit codes:

| Code | Meaning |
| --- | --- |
| 0 | The evaluation passed |
| 1 | The evaluation failed |
| 2 | The config, the adapter or a test case can not be used; nothing ran |

### Results

Each evaluation writes a folder into `results_dir`, named after its start
time and `system_version`. Each run's folder is named after the last two
folders of its test case's path, such as `crm_accounts/v0` for
`s3://bucket/test_cases/crm_accounts/v0`. An evaluation whose test cases share
these two folders is refused before it starts, because their runs would be
saved in the same place.

```text
results/2026-11-28_0945_1.2.0/
    evaluation.yaml                 the config used and the result
    test_cases.parquet              one row per test case
    runs/test_cases/medicines/run_1/
        run.parquet                 the run's scores, time, errors and metadata
        columns.parquet             the scores per column
        failed_cells.parquet        each cell labeled incorrect, missed, fabricated or changed
        output.parquet              the scored output table, unless save_outputs is false
```

## Status

Currently in development.
