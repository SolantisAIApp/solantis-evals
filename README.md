# solantis-evals

Evaluates systems that fill missing values in tabular data against a known
ground truth.

It compares what a system filled with what is true, cell by cell, and
measures what each run cost and how long it took. Every score has a target,
and every target is configurable. It works for any system that takes a table
with gaps and returns the same table with some of them filled, whether an AI
agent, a rule-based pipeline or a statistical imputer.

## What it compares

Three tables with the same rows and the same columns, as CSV or Parquet:

| Table | What it is |
| --- | --- |
| Input | The table as given to the system, with its missing cells |
| Output | The table the system returned |
| Ground truth | The same table with every value that can be known filled in, and empty where a cell cannot be known and must stay empty |

A cell is missing when it is empty or holds only spaces. Rows are matched by
their position, so the three tables must be in the same row order.

## What it counts

Every cell falls into exactly one group.

| Cell in the input | Ground truth | Output | Group |
| --- | --- | --- | --- |
| Missing | Has a value | The same value | Correct fill |
| Missing | Has a value | A different value | Wrong fill |
| Missing | Has a value | Empty | Missed |
| Missing | Empty | Has a value | Made-up fill |
| Missing | Empty | Empty | Rightly left empty |
| Has a value | | The same value | Original kept |
| Has a value | | Changed or emptied | Original changed |

Two values are the same when they are equal as numbers, as dates, or as
text without surrounding spaces. Text is case-sensitive. A dataset can add
rules for values that mean the same, for example two accepted names of one
city.

## Scores for one run

### Quality

Each quality score is reported for the whole table and for each column.

| Score | Formula | Question it answers | Default target |
| --- | --- | --- | --- |
| Accuracy | Correct fills / all fills | Can the filled values be trusted? | At least 85% |
| Recall | Correct fills / cells that can be filled | How much of what could be filled was filled? | At least 70% |
| Fabrication | Made-up fills / cells that must stay empty | Did the system invent values that do not exist? | At most 3% |
| Non-destructiveness | Originals kept / all original cells | Did the system leave the given data alone? | 100% |

"All fills" are the correct, wrong and made-up fills together.

### Cost and time

The system under test reports what a run cost and how long it took. Each is
compared with its target.

| Score | What is measured | Question it answers | Default target |
| --- | --- | --- | --- |
| Cost | Cost of the run | Is a run affordable? | At most $2 |
| Time | Time from submitting the table to receiving the result | Does a run finish in a time users accept? | At most 4 minutes |

## Scores across runs

A single run does not show whether a system is good or was lucky, so each
dataset is run several times: 3 times by default, and 10 times when the 3
runs disagree.

| Score | Formula | Question it answers |
| --- | --- | --- |
| Reliability | Runs that meet every target / runs of one dataset | Does the system reach its targets repeatedly, or by chance? |
| Generalization | Datasets whose runs meet every target / datasets | Does the system work across different kinds of data? |

## Targets

The default targets are the ones Solantis uses. Set your own in a targets
file, for the whole evaluation or for one dataset:

```yaml
accuracy: 0.85
recall: 0.70
fabrication: 0.03
non_destructiveness: 1.0
cost_usd: 2.0
time_seconds: 240
runs_per_dataset: 3
```

## Status

Under construction. Installation and usage follow with the first release.
The same approach applies to other work on tabular data, such as systems
that improve data quality, and the package will be extended to cover them.
