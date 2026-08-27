"""Producer entry point: `fraudpipe-producer` (FR-1, FR-2).

Replays the Sparkov dataset to Kafka as JSON envelopes at a fixed rate
(default 50 tx/s) or with the original inter-arrival pattern compressed by
--speedup.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from fraudpipe.producer.pacer import FixedRatePacer, Pacer, SpeedupPacer
from fraudpipe.producer.replay import ReplayProducer
from fraudpipe.producer.sink import ChaosSink, ConsoleSink, KafkaSink, MessageSink
from fraudpipe.producer.source import SparkovCsvSource

DEFAULT_CSVS = [
    Path("data/raw/sparkov/fraudTrain.csv"),
    Path("data/raw/sparkov/fraudTest.csv"),
]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="fraudpipe-producer", description=__doc__)
    pace = parser.add_mutually_exclusive_group()
    pace.add_argument("--rate", type=float, default=None,
                      help="emit at a fixed rate of N tx/s (default 50)")
    pace.add_argument("--speedup", type=float, default=None,
                      help="preserve original inter-arrival gaps compressed by this factor")
    parser.add_argument("--topic", default="transactions")
    parser.add_argument("--bootstrap-servers", default="localhost:9092")
    parser.add_argument("--sink", choices=["kafka", "console"], default="kafka")
    parser.add_argument("--csv", nargs="+", type=Path, default=DEFAULT_CSVS,
                        help="Sparkov CSV files to replay, in order")
    parser.add_argument("--loop", action="store_true",
                        help="restart the dataset when exhausted")
    parser.add_argument("--limit", type=int, default=None,
                        help="stop after N transactions")
    parser.add_argument("--malform-every", type=int, default=None,
                        help="corrupt every Nth payload (dead-letter demo)")
    args = parser.parse_args(argv)
    if args.rate is None and args.speedup is None:
        args.rate = 50.0
    return args


def make_pacer(args: argparse.Namespace) -> Pacer:
    if args.speedup is not None:
        return SpeedupPacer(speedup=args.speedup)
    return FixedRatePacer(rate_per_sec=args.rate)


def make_sink(args: argparse.Namespace) -> MessageSink:
    if args.sink == "console":
        sink: MessageSink = ConsoleSink()
    else:
        sink = KafkaSink.for_bootstrap_servers(args.bootstrap_servers, topic=args.topic)
    if args.malform_every is not None:
        sink = ChaosSink(sink, corrupt_every=args.malform_every)
    return sink


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    source = SparkovCsvSource(args.csv)
    producer = ReplayProducer(
        source=source,
        sink=make_sink(args),
        pacer=make_pacer(args),
        loop=args.loop,
        limit=args.limit,
    )
    stats = producer.run()
    print(f"replay finished: {stats.produced} produced, {source.skipped} malformed rows skipped",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
