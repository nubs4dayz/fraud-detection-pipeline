import json
import uuid

from fraudpipe.domain.envelope import TransactionEnvelope
from fraudpipe.domain.transaction import Transaction

from tests.unit.test_transaction import SPARKOV_ROW


def make_txn() -> Transaction:
    return Transaction.from_sparkov_row(SPARKOV_ROW)


class TestEnvelopeWrap:
    def test_wrap_produces_versioned_envelope_with_event_identity(self) -> None:
        env = TransactionEnvelope.wrap(make_txn(), produced_at="2026-07-11T12:00:00+00:00")

        assert env.schema_version == 1
        assert env.produced_at == "2026-07-11T12:00:00+00:00"
        uuid.UUID(env.event_id)  # a real generated uuid

    def test_checkpoint1_envelope_is_human_by_default(self) -> None:
        env = TransactionEnvelope.wrap(make_txn(), produced_at="2026-07-11T12:00:00+00:00")

        assert env.agentic.human_present is True
        assert env.agentic.agent_id is None
        assert env.agentic.protocol is None
        assert env.agentic.mandate_id is None
        assert env.agentic.mandate_hash is None
        assert env.agentic.intent_scope is None


class TestEnvelopeJson:
    def test_json_matches_prd_wire_shape(self) -> None:
        env = TransactionEnvelope.wrap(make_txn(), produced_at="2026-07-11T12:00:00+00:00")
        wire = json.loads(env.to_json())

        assert set(wire) == {"schema_version", "event_id", "produced_at", "transaction", "agentic"}
        assert wire["transaction"]["trans_num"] == SPARKOV_ROW["trans_num"]
        assert wire["transaction"]["amt"] == 4.97
        assert "cc_num" not in wire["transaction"]  # only the hash crosses the wire
        assert wire["transaction"]["cc_num_hash"]
        assert set(wire["agentic"]) == {
            "human_present", "agent_id", "protocol", "mandate_id", "mandate_hash", "intent_scope",
        }

    def test_round_trip_preserves_envelope(self) -> None:
        env = TransactionEnvelope.wrap(make_txn(), produced_at="2026-07-11T12:00:00+00:00")
        back = TransactionEnvelope.from_json(env.to_json())

        assert back.event_id == env.event_id
        assert back.produced_at == env.produced_at
        assert back.transaction.trans_num == env.transaction.trans_num
        assert back.transaction.amt == env.transaction.amt
        assert back.agentic.human_present is True
