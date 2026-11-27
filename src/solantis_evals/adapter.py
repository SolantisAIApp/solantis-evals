"""Connects the system under test through its adapter function."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SystemOutput:
    """What an adapter function returns for one run.

    Attributes:
        output_path: The filled table the system wrote, .csv or .parquet,
            local or a storage address.
        metadata: Values the system records with the run, which are not
            evaluated, e.g. {'run_id': 'a41c9e07', 'cost_usd': 1.42}. Each
            key becomes a column of the run's results, unchanged.
    """

    output_path: str
    metadata: dict[str, str | float] = field(default_factory=dict)
