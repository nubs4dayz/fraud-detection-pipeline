"""Core transaction domain object, normalized from the Sparkov CSV schema."""
from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any, Callable, Mapping

from fraudpipe.domain.errors import InvalidTransactionError


class Transaction:
    """A single card transaction.

    Encapsulates the normalized fields of one Sparkov record. The raw card
    number never enters the object — only its SHA-256 hash, so downstream
    layers cannot leak it.
    """

    def __init__(
        self,
        *,
        trans_num: str,
        ts: str,
        cc_num_hash: str,
        merchant: str,
        category: str,
        amt: float,
        lat: float,
        long: float,
        merch_lat: float,
        merch_long: float,
        city_pop: int,
        job: str,
        dob: str,
        is_fraud: int,
    ) -> None:
        self._trans_num = trans_num
        self._ts = ts
        self._cc_num_hash = cc_num_hash
        self._merchant = merchant
        self._category = category
        self._amt = amt
        self._lat = lat
        self._long = long
        self._merch_lat = merch_lat
        self._merch_long = merch_long
        self._city_pop = city_pop
        self._job = job
        self._dob = dob
        self._is_fraud = is_fraud

    @classmethod
    def from_sparkov_row(cls, row: Mapping[str, str]) -> "Transaction":
        """Build a Transaction from one raw Sparkov CSV row (all values strings).

        Raises InvalidTransactionError naming the offending field on any
        missing or unparseable value.
        """
        def field(name: str, convert: Callable[[str], Any] = str) -> Any:
            if name not in row:
                raise InvalidTransactionError(name, "missing")
            try:
                return convert(row[name])
            except (ValueError, TypeError) as exc:
                raise InvalidTransactionError(name, str(exc)) from exc

        ts = field(
            "trans_date_trans_time",
            lambda v: datetime.strptime(v, "%Y-%m-%d %H:%M:%S"),
        )
        amt = field("amt", float)
        if amt < 0:
            raise InvalidTransactionError("amt", f"must be non-negative, got {amt}")
        return cls(
            trans_num=field("trans_num"),
            ts=ts.isoformat(),
            cc_num_hash=cls._hash_card_number(field("cc_num")),
            merchant=field("merchant"),
            category=field("category"),
            amt=amt,
            lat=field("lat", float),
            long=field("long", float),
            merch_lat=field("merch_lat", float),
            merch_long=field("merch_long", float),
            city_pop=field("city_pop", int),
            job=field("job"),
            dob=field("dob"),
            is_fraud=field("is_fraud", int),
        )

    def to_dict(self) -> dict[str, Any]:
        """Wire representation of the `transaction` block (PRD §3.3)."""
        return {
            "trans_num": self._trans_num,
            "ts": self._ts,
            "cc_num_hash": self._cc_num_hash,
            "merchant": self._merchant,
            "category": self._category,
            "amt": self._amt,
            "lat": self._lat,
            "long": self._long,
            "merch_lat": self._merch_lat,
            "merch_long": self._merch_long,
            "city_pop": self._city_pop,
            "job": self._job,
            "dob": self._dob,
            "is_fraud": self._is_fraud,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Transaction":
        return cls(**d)

    def with_ts(self, ts: str) -> "Transaction":
        """Copy of this transaction re-stamped to a new event time (replay)."""
        d = self.to_dict()
        d["ts"] = ts
        return Transaction.from_dict(d)

    @staticmethod
    def _hash_card_number(cc_num: str) -> str:
        return hashlib.sha256(cc_num.encode("utf-8")).hexdigest()

    @property
    def trans_num(self) -> str:
        return self._trans_num

    @property
    def ts(self) -> str:
        return self._ts

    @property
    def cc_num_hash(self) -> str:
        return self._cc_num_hash

    @property
    def merchant(self) -> str:
        return self._merchant

    @property
    def category(self) -> str:
        return self._category

    @property
    def amt(self) -> float:
        return self._amt

    @property
    def lat(self) -> float:
        return self._lat

    @property
    def long(self) -> float:
        return self._long

    @property
    def merch_lat(self) -> float:
        return self._merch_lat

    @property
    def merch_long(self) -> float:
        return self._merch_long

    @property
    def city_pop(self) -> int:
        return self._city_pop

    @property
    def job(self) -> str:
        return self._job

    @property
    def dob(self) -> str:
        return self._dob

    @property
    def is_fraud(self) -> int:
        return self._is_fraud
