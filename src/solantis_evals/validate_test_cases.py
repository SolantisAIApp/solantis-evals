"""Validates test cases: their test_case.yaml and the files it names."""

import posixpath
from dataclasses import dataclass

import fsspec
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from solantis_evals.config import describe_errors
from solantis_evals.errors import ConfigError

TEST_CASE_FILE = 'test_case.yaml'
TABLE_ENDINGS = ('.csv', '.parquet')
ACCEPTED_ANSWERS_ENDINGS = ('.json',)


class TestCaseFile(BaseModel):
    """The fields of a test_case.yaml, as written in it."""

    model_config = ConfigDict(extra='forbid')

    input: str
    truth: str
    id_columns: list[str]
    sources: list[str] = []
    accepted_answers: str | None = None


@dataclass(frozen=True)
class TestCase:
    """A test case, with the full path of every file it names.

    Attributes:
        path: The test case's folder, as given, without a trailing slash.
            It identifies the test case, e.g. 's3://bucket/crm/v0'.
        input: The table given to the system.
        truth: The ground truth.
        id_columns: The columns that together identify a row, e.g.
            ['position_id']; empty to match rows by their position.
        sources: The source tables given to the system with the input.
        accepted_answers: The JSON file of cells with several correct
            values, or None.
    """

    path: str
    input: str
    truth: str
    id_columns: list[str]
    sources: list[str]
    accepted_answers: str | None


def join_path(folder: str, file_name: str) -> str:
    """Make a file name from test_case.yaml a full path.

    Args:
        folder: The test case's folder, local or a storage address.
        file_name: A name relative to the folder, or a storage address.

    Returns:
        The storage address unchanged, else the name inside the folder,
        e.g. 's3://bucket/crm/v0/crm_accounts.csv'.
    """
    if '://' in file_name:
        return file_name
    return posixpath.join(folder, file_name)


def file_exists(path: str) -> bool:
    """Check that a local file or a file in storage exists.

    Args:
        path: The file's path or storage address.

    Returns:
        True when the file exists.
    """
    file_system, file_path = fsspec.core.url_to_fs(path)
    return file_system.exists(file_path)


def read_test_case_file(yaml_path: str) -> TestCaseFile:
    """Read and check the fields of a test_case.yaml.

    Args:
        yaml_path: The test_case.yaml's path or storage address.

    Returns:
        Its fields.

    Raises:
        ConfigError: The file is not valid YAML, a required field is
            missing, a field is unknown, or a file has the wrong ending.
    """
    with fsspec.open(yaml_path, 'r') as file:
        text = file.read()
    try:
        settings = yaml.safe_load(text) or {}
        if isinstance(settings, dict) and 'id_columns' not in settings:
            raise ConfigError(
                f'{yaml_path}: id_columns is missing. List the columns that '
                'together identify a row, e.g. id_columns: [order_id], or '
                'write id_columns: [] to match rows by their position'
            )
        fields = TestCaseFile.model_validate(settings)
    except yaml.YAMLError as error:
        message = f'{yaml_path} is not valid YAML: {error}'
        raise ConfigError(message) from error
    except ValidationError as error:
        raise ConfigError(describe_errors(error, yaml_path)) from error

    wrong_endings = [
        name
        for name in (fields.input, fields.truth, *fields.sources)
        if not name.lower().endswith(TABLE_ENDINGS)
    ]
    answers = fields.accepted_answers
    if answers and not answers.lower().endswith(ACCEPTED_ANSWERS_ENDINGS):
        wrong_endings.append(answers)
    if wrong_endings:
        raise ConfigError(
            f'{yaml_path}: wrong file ending for {wrong_endings}; tables '
            'must be .csv or .parquet, accepted answers .json'
        )
    return fields


def validate_test_case(path: str) -> TestCase:
    """Validate a test case and return it with the full path of each file.

    Args:
        path: The test case's folder, local or a storage address starting
            with s3://, gs:// or az://.

    Returns:
        The test case.

    Raises:
        ConfigError: test_case.yaml is missing or invalid, or a file it
            names does not exist.
    """
    folder = path.rstrip('/')
    yaml_path = join_path(folder, TEST_CASE_FILE)
    # the folder holds a test_case.yaml
    if not file_exists(yaml_path):
        raise ConfigError(f'{folder}: no {TEST_CASE_FILE} found')
    # its fields: input and truth set, no unknown field, right file endings
    fields = read_test_case_file(yaml_path)

    test_case = TestCase(
        path=folder,
        input=join_path(folder, fields.input),
        truth=join_path(folder, fields.truth),
        id_columns=fields.id_columns,
        sources=[join_path(folder, name) for name in fields.sources],
        accepted_answers=(
            join_path(folder, fields.accepted_answers)
            if fields.accepted_answers
            else None
        ),
    )
    # every file the test_case.yaml names exists
    named_files = [test_case.input, test_case.truth, *test_case.sources]
    if test_case.accepted_answers:
        named_files.append(test_case.accepted_answers)
    missing_files = [name for name in named_files if not file_exists(name)]
    if missing_files:
        raise ConfigError(f'{folder}: files not found: {missing_files}')
    return test_case


def validate_test_cases(paths: list[str]) -> dict[str, str | None]:
    """Validate every test case and collect the problems, without stopping.

    Args:
        paths: The test cases' folders, e.g. the config's test_cases.

    Returns:
        Per folder its error, or None when the test case is valid.
    """
    errors: dict[str, str | None] = {}
    for path in paths:
        try:
            validate_test_case(path)
            errors[path] = None
        except (ConfigError, OSError) as error:
            errors[path] = str(error)
    return errors
