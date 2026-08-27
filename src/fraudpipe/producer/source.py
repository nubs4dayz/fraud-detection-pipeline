"""Transaction sources: where replayable transactions come from."""
from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator, Sequence

from fraudpipe.domain.errors import InvalidTransactionError
from fraudpipe.domain.transaction import Transaction

DATASET_HINT = (
    "Sparkov CSV not found: {path}. Download the dataset from "
    "https://www.kaggle.com/datasets/kartik2112/fraud-detection and place "
    "fraudTrain.csv / fraudTest.csv under data/raw/sparkov/."
)


class TransactionSource(ABC):
    """Iterable stream of Transactions to replay."""

    @abstractmethod
    def __iter__(self) -> Iterator[Transaction]: ...


class SparkovCsvSource(TransactionSource):
    """Reads Sparkov CSV files in order; malformed rows are skipped and counted."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self._paths = [Path(p) for p in paths]
        for p in self._paths:
            if not p.exists():
                raise FileNotFoundError(DATASET_HINT.format(path=p))
        self._skipped = 0

    def __iter__(self) -> Iterator[Transaction]:
        for path in self._paths:
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        yield Transaction.from_sparkov_row(row)
                    except InvalidTransactionError:
                        self._skipped += 1

    @property
    def skipped(self) -> int:
        """Number of malformed rows dropped so far."""
        return self._skipped
