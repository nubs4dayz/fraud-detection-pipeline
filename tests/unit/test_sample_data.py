from pathlib import Path

from fraudpipe.producer.sample_data import SampleDataGenerator
from fraudpipe.producer.source import SparkovCsvSource


class TestSampleDataGenerator:
    def test_writes_sparkov_compatible_csv(self, tmp_path: Path) -> None:
        out = tmp_path / "sample.csv"
        SampleDataGenerator(seed=42).write_csv(out, rows=50)

        txns = list(SparkovCsvSource([out]))

        assert len(txns) == 50
        assert all(t.amt > 0 for t in txns)
        # timestamps are ordered like a real replay dataset
        times = [t.ts for t in txns]
        assert times == sorted(times)

    def test_same_seed_same_data(self, tmp_path: Path) -> None:
        a, b = tmp_path / "a.csv", tmp_path / "b.csv"
        SampleDataGenerator(seed=7).write_csv(a, rows=20)
        SampleDataGenerator(seed=7).write_csv(b, rows=20)

        assert a.read_text() == b.read_text()

    def test_contains_some_fraud_labels(self, tmp_path: Path) -> None:
        out = tmp_path / "sample.csv"
        SampleDataGenerator(seed=42).write_csv(out, rows=500)

        labels = {t.is_fraud for t in SparkovCsvSource([out])}
        assert labels == {0, 1}
