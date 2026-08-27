"""Kafka wire envelope: schema-versioned wrapper carrying the transaction
plus the agentic-commerce context (PRD §3.3).

Checkpoint 1 streams human transactions, so the agentic block defaults to
"human present, no agent" — the schema needs no rework when agentic
scenarios arrive (PRD G3).
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Mapping, Optional

from fraudpipe.domain.transaction import Transaction

SCHEMA_VERSION = 1


class AgenticContext:
    """Agent/protocol/mandate metadata attached to every transaction."""

    def __init__(
        self,
        *,
        human_present: bool,
        agent_id: Optional[str] = None,
        protocol: Optional[str] = None,
        mandate_id: Optional[str] = None,
        mandate_hash: Optional[str] = None,
        intent_scope: Optional[str] = None,
    ) -> None:
        self._human_present = human_present
        self._agent_id = agent_id
        self._protocol = protocol
        self._mandate_id = mandate_id
        self._mandate_hash = mandate_hash
        self._intent_scope = intent_scope

    @classmethod
    def human(cls) -> "AgenticContext":
        """Checkpoint-1 default: a human-initiated transaction, no agent."""
        return cls(human_present=True)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "AgenticContext":
        return cls(
            human_present=d["human_present"],
            agent_id=d.get("agent_id"),
            protocol=d.get("protocol"),
            mandate_id=d.get("mandate_id"),
            mandate_hash=d.get("mandate_hash"),
            intent_scope=d.get("intent_scope"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "human_present": self._human_present,
            "agent_id": self._agent_id,
            "protocol": self._protocol,
            "mandate_id": self._mandate_id,
            "mandate_hash": self._mandate_hash,
            "intent_scope": self._intent_scope,
        }

    @property
    def human_present(self) -> bool:
        return self._human_present

    @property
    def agent_id(self) -> Optional[str]:
        return self._agent_id

    @property
    def protocol(self) -> Optional[str]:
        return self._protocol

    @property
    def mandate_id(self) -> Optional[str]:
        return self._mandate_id

    @property
    def mandate_hash(self) -> Optional[str]:
        return self._mandate_hash

    @property
    def intent_scope(self) -> Optional[str]:
        return self._intent_scope


class TransactionEnvelope:
    """The unit that crosses Kafka: versioned, identified, timestamped."""

    def __init__(
        self,
        *,
        event_id: str,
        produced_at: str,
        transaction: Transaction,
        agentic: AgenticContext,
        schema_version: int = SCHEMA_VERSION,
    ) -> None:
        self._event_id = event_id
        self._produced_at = produced_at
        self._transaction = transaction
        self._agentic = agentic
        self._schema_version = schema_version

    @classmethod
    def wrap(
        cls,
        transaction: Transaction,
        *,
        produced_at: str,
        agentic: Optional[AgenticContext] = None,
    ) -> "TransactionEnvelope":
        return cls(
            event_id=str(uuid.uuid4()),
            produced_at=produced_at,
            transaction=transaction,
            agentic=agentic or AgenticContext.human(),
        )

    def to_json(self) -> str:
        return json.dumps(
            {
                "schema_version": self._schema_version,
                "event_id": self._event_id,
                "produced_at": self._produced_at,
                "transaction": self._transaction.to_dict(),
                "agentic": self._agentic.to_dict(),
            },
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, payload: str) -> "TransactionEnvelope":
        d = json.loads(payload)
        return cls(
            event_id=d["event_id"],
            produced_at=d["produced_at"],
            transaction=Transaction.from_dict(d["transaction"]),
            agentic=AgenticContext.from_dict(d["agentic"]),
            schema_version=d["schema_version"],
        )

    @property
    def schema_version(self) -> int:
        return self._schema_version

    @property
    def event_id(self) -> str:
        return self._event_id

    @property
    def produced_at(self) -> str:
        return self._produced_at

    @property
    def transaction(self) -> Transaction:
        return self._transaction

    @property
    def agentic(self) -> AgenticContext:
        return self._agentic
