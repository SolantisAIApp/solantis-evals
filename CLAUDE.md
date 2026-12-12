# solantis-evals

An open-source Python package that evaluates any system that fills missing values in tables,
against versioned test cases with ground truth. It scores accuracy, recall, fabrication,
non-destructiveness, time, run pass rate and generalization.

Git mode: read-only
<!-- Switches to "PR workflow" once main has branch protection, required checks and Claude's own
GitHub identity. -->

@.claude/shared/llm-apps.md
@.claude/shared/data.md
<!-- The global rules are copied into .claude/rules/global/ and .claude/shared/, so CI and the
reviewer see them too. Refresh the copies when ~/.claude changes. -->


## Commands

Poetry, never uv. If the Solantis backend venv is active in the shell, prefix the commands with
`env -u VIRTUAL_ENV`.

- Install: `poetry install`
- Test everything: `poetry run pytest tests`
- Test one: `poetry run pytest tests/test_<area>.py::test_<case>`
- Lint and format: `poetry run ruff check .` and `poetry run ruff format .`
- Type check: `poetry run mypy src`
- Run an evaluation: `solantis-evals evaluate --config <file>`. It calls the system under test,
  which may cost money, so ask first with the reason and the estimated cost.

## Architecture

- `config`: Pydantic models with `extra=forbid`, and errors that name the bad setting.
- `load`, `compare`, `score`: read the tables, compare cell by cell, compute the metrics.
- The harness calls the system through an adapter function, once per run, in parallel up to
  `max_parallel_runs`. It writes each run's results atomically as they arrive, so `--resume`
  skips finished runs.
- The CLI prints summaries that must match the saved result tables exactly.

## Package rules

- The core stays framework-neutral. It never imports Solantis, and the Solantis adapter lives
  in the Solantis repo. A CI check enforces this.
- A config or test-case problem stops the harness. A broken system output fails only that run.
- Cost isn't measured by the package. The system returns only the filled table, and the package
  measures time.
- The README defines each concept once, in a terse technical tone. Follow open-source best
  practice: this repo is public and read by employers.
- Short plain module names.

## Tests

- Tests live in `tests/` and run in CI. Library tests use small synthetic tables, because the
  package must work on any table. Add at least one test that runs the harness on a real test
  case (`crm_accounts` v0).
- Add this to the default test report: the scores table the CLI printed, next to the saved
  results.

## Release

- Semantic versioning in `pyproject.toml`. A release PR updates the version, the README and
  the changelog. Publishing is done by the owner.
