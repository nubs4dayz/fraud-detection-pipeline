"""Round-trip the producer against a real Kafka broker (testcontainers)."""
import json
from pathlib import Path
from typing import Iterator

import pytest

pytest.importorskip("testcontainers.kafka")
from confluent_kafka import Consumer, Message
from testcontainers.kafka import KafkaContainer

from fraudpipe.domain.envelope import TransactionEnvelope
from fraudpipe.producer.pacer import FixedRatePacer
from fraudpipe.producer.replay import ReplayProducer
from fraudpipe.producer.sink import KafkaSink
from fraudpipe.producer.source import SparkovCsvSource

from tests.unit.test_sparkov_source import write_csv
from tests.unit.test_transaction import SPARKOV_ROW

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]


@pytest.fixture(scope="module")
def kafka_bootstrap() -> Iterator[str]:
    with KafkaContainer(image="confluentinc/cp-kafka:7.6.1") as kafka:
        yield kafka.get_bootstrap_server()


def consume_all(bootstrap: str, topic: str, expected: int, timeout_s: float = 30.0) -> list[Message]:
    consumer = Consumer(
        {
            "bootstrap.servers": bootstrap,
            "group.id": "it-verifier",
            "auto.offset.reset": "earliest",
        }
    )
    consumer.subscribe([topic])
    messages: list[Message] = []
    import time

    deadline = time.monotonic() + timeout_s
    while len(messages) < expected and time.monotonic() < deadline:
        msg = consumer.poll(1.0)
        if msg is not None and msg.error() is None:
            messages.append(msg)
    consumer.close()
    return messages


class TestProducerAgainstRealKafka:
    def test_envelopes_survive_the_broker_keyed_and_parseable(self, kafka_bootstrap: str, tmp_path: Path) -> None:
        csv_path = tmp_path / "sample.csv"
        rows = [
            dict(SPARKOV_ROW, trans_num=f"tx-{i}", trans_date_trans_time=f"2019-01-01 00:00:{i:02d}")
            for i in range(5)
        ]
        write_csv(csv_path, rows)

        producer = ReplayProducer(
            source=SparkovCsvSource([csv_path]),
            sink=KafkaSink.for_bootstrap_servers(kafka_bootstrap, topic="transactions"),
            pacer=FixedRatePacer(rate_per_sec=1000),
        )
        stats = producer.run()
        assert stats.produced == 5

        messages = consume_all(kafka_bootstrap, "transactions", expected=5)
        assert len(messages) == 5

        envelopes = []
        for m in messages:
            value = m.value()
            assert value is not None
            envelopes.append(TransactionEnvelope.from_json(value.decode()))
        # all five distinct transactions arrived, schema-valid
        assert {e.transaction.trans_num for e in envelopes} == {f"tx-{i}" for i in range(5)}
        # keyed by card hash (per-customer partition ordering)
        for m, e in zip(messages, envelopes):
            key = m.key()
            assert key is not None
            assert key.decode() == e.transaction.cc_num_hash
        # re-stamped to replay time, not 2019 event time
        assert all(e.transaction.ts.startswith("20") and not e.transaction.ts.startswith("2019")
                   for e in envelopes)
        # same card → same partition (ordering guarantee holds)
        assert len({m.partition() for m in messages}) == 1
