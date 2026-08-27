import csv
from pathlib import Path
from typing import Iterable, Mapping

import pytest

from fraudpipe.producer.source import SparkovCsvSource, TransactionSource

from tests.unit.test_transaction import SPARKOV_ROW


def write_csv(path: Path, rows: Iterable[Mapping[str, str]]) -> None:
    fieldnames = list(SPARKOV_ROW.keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class TestSparkovCsvSource:
    def test_is_a_transaction_source(self) -> None:
        assert issubclass(SparkovCsvSource, TransactionSource)

    def test_yields_transactions_in_file_order(self, tmp_path: Path) -> None:
        p = tmp_path / "part.csv"
        write_csv(p, [
            dict(SPARKOV_ROW, trans_num="aaa", amt="1.00"),
            dict(SPARKOV_ROW, trans_num="bbb", amt="2.00"),
        ])

        txns = list(SparkovCsvSource([p]))

        assert [t.trans_num for t in txns] == ["aaa", "bbb"]
        assert txns[1].amt == 2.00

    def test_concatenates_multiple_files(self, tmp_path: Path) -> None:
        p1, p2 = tmp_path / "train.csv", tmp_path / "test.csv"
        write_csv(p1, [dict(SPARKOV_ROW, trans_num="from-train")])
        write_csv(p2, [dict(SPARKOV_ROW, trans_num="from-test")])

        assert [t.trans_num for t in SparkovCsvSource([p1, p2])] == ["from-train", "from-test"]

    def test_skips_malformed_rows_and_counts_them(self, tmp_path: Path) -> None:
        p = tmp_path / "part.csv"
        write_csv(p, [
            dict(SPARKOV_ROW, trans_num="good-1"),
            dict(SPARKOV_ROW, trans_num="bad", amt="oops"),
            dict(SPARKOV_ROW, trans_num="good-2"),
        ])
        source = SparkovCsvSource([p])

        assert [t.trans_num for t in source] == ["good-1", "good-2"]
        assert source.skipped == 1

    def test_missing_file_fails_fast_with_download_instructions(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="kartik2112/fraud-detection"):
            SparkovCsvSource([tmp_path / "nope.csv"])
