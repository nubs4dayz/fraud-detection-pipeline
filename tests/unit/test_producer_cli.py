import pytest

from fraudpipe.producer import cli
from fraudpipe.producer.pacer import FixedRatePacer, SpeedupPacer


class TestProducerCliParsing:
    def test_defaults_match_prd(self) -> None:
        args = cli.parse_args([])

        assert args.rate == 50.0          # PRD §4.1 default ~50 tx/s
        assert args.speedup is None
        assert args.topic == "transactions"
        assert args.bootstrap_servers == "localhost:9092"
        assert args.sink == "kafka"
        assert args.loop is False
        assert args.limit is None
        assert args.malform_every is None
        assert [str(p) for p in args.csv] == [
            "data/raw/sparkov/fraudTrain.csv",
            "data/raw/sparkov/fraudTest.csv",
        ]

    def test_rate_and_speedup_are_mutually_exclusive(self) -> None:
        with pytest.raises(SystemExit):
            cli.parse_args(["--rate", "100", "--speedup", "60"])

    def test_pacer_factory_picks_strategy_from_args(self) -> None:
        assert isinstance(cli.make_pacer(cli.parse_args([])), FixedRatePacer)
        assert isinstance(cli.make_pacer(cli.parse_args(["--speedup", "60"])), SpeedupPacer)

    def test_full_flag_set_parses(self) -> None:
        args = cli.parse_args(
            ["--speedup", "120", "--loop", "--limit", "1000",
             "--malform-every", "200", "--sink", "console",
             "--csv", "a.csv", "b.csv"]
        )

        assert args.speedup == 120.0
        assert args.loop is True
        assert args.limit == 1000
        assert args.malform_every == 200
        assert args.sink == "console"
        assert [str(p) for p in args.csv] == ["a.csv", "b.csv"]
