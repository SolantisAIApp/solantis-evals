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

| Cell in the input | Ground truth | Output | Group |
| --- | --- | --- | --- |
| Missing | Has a value | A correct value | Correct fill |
| Missing | Has a value | Another value | Wrong fill |
| Missing | Has a value | Empty | Missed |
| Missing | Empty | Has a value | Made-up fill |
| Missing | Empty | Empty | Rightly left empty |
| Has a value | | The same value | Original kept |
| Has a value | | Changed or emptied | Original changed |

Values are compared as numbers, as dates, or as text without surrounding
spaces. Text is case-sensitive.

## Scores of one run

The quality scores are reported for the whole table and for each column.

| Score | Formula | Question it answers | Default threshold |
| --- | --- | --- | --- |
| Accuracy | Correct fills / all fills | Can the filled values be trusted? | At least 85% |
| Recall | Correct fills / cells that can be filled | How much of what could be filled was filled? | At least 70% |
| Fabrication | Made-up fills / cells that must stay empty | Did the system invent values that do not exist? | 0% |
| Non-destructiveness | Originals kept / all original cells | Did the system leave the given data alone? | 100% |
| Time | Seconds from handing the input to the system until its output is returned | Does a run finish in a time users accept? | At most 240 seconds |

"All fills" are the correct, wrong and made-up fills together. A run passes
when every column meets every threshold. The scores of the whole table are
reported too, but do not decide whether a run passes, since they can hide a
column that was not filled at all.

## Scores across runs

A system built on AI models rarely returns the same output twice, so a single
run can pass by chance. Each test case is therefore run several times, 3 by
default.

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

| Argument | What it is |
| --- | --- |
| `input_path` | The test case's input table, the table with the gaps |
| `source_paths` | The test case's source tables, which the system may use to fill the gaps |
| `output_dir` | An empty local folder for this run, to write the filled table into |

`input_path` and `source_paths` are local paths for a local test case and
storage addresses such as `s3://…` for a test case in storage.

The function returns a `SystemOutput`:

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
system's own id for the run or what the run cost. solantis-evals writes each
key as its own column into the run's results, unchanged, next to the
scores, so you can link each result back to your system's records:

```python
return SystemOutput(
    output_path=f'{output_dir}/filled.csv',
    metadata={'run_id': 'a41c9e07', 'cost_usd': 1.42},
)
```

| test_case | run | seconds | accuracy | recall | ... | passed | run_id | cost_usd |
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
save_outputs: false
system_version: 1.2.0
```

The settings that control how runs execute and where results go:

| Setting | Default | What it sets |
| --- | --- | --- |
| `runs_per_test_case` | `3` | The number of runs per test case |
| `max_parallel_runs` | `2` | The maximum number of runs executed concurrently. Raise it as far as your system's rate limits and costs allow; `1` runs them sequentially. |
| `results_dir` | `results` | Where results are written: a local folder, relative to the working directory, or a storage address, see Storage access |
| `save_outputs` | `true` | `true` saves each scored output table as `output.parquet` in its run's results folder. `false` saves only `output_path`, the address the adapter returned. |

## Status

Currently in development.
