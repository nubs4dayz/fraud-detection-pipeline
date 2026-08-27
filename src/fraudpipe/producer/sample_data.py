"""Deterministic Sparkov-shaped sample data, for demos and tests that must
run before the real Kaggle dataset has been downloaded (and in CI)."""
from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

_CATEGORIES = [
    "grocery_pos", "misc_net", "shopping_pos", "gas_transport",
    "entertainment", "food_dining", "health_fitness", "travel",
]
_JOBS = ["Psychologist, counselling", "Engineer, site", "Barista", "Data analyst"]
_MERCHANTS = [f"fraud_Merchant-{i}" for i in range(40)]


class SampleDataGenerator:
    """Seeded generator producing rows with the exact Sparkov CSV header."""

    FIELDNAMES = [
        "", "trans_date_trans_time", "cc_num", "merchant", "category", "amt",
        "first", "last", "gender", "street", "city", "state", "zip", "lat",
        "long", "city_pop", "job", "dob", "trans_num", "unix_time",
        "merch_lat", "merch_long", "is_fraud",
    ]

    def __init__(self, *, seed: int, fraud_rate: float = 0.02) -> None:
        self._seed = seed
        self._fraud_rate = fraud_rate

    def write_csv(self, path: Path, *, rows: int) -> None:
        rng = random.Random(self._seed)
        start = datetime(2019, 1, 1, 0, 0, 0)
        cards = [str(rng.randrange(4_000_000_000_000_000, 5_000_000_000_000_000))
                 for _ in range(max(10, rows // 20))]

        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writeheader()
            ts = start
            for i in range(rows):
                ts += timedelta(seconds=rng.randrange(1, 120))
                lat, long = 30 + rng.random() * 15, -120 + rng.random() * 40
                writer.writerow(
                    {
                        "": str(i),
                        "trans_date_trans_time": ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "cc_num": rng.choice(cards),
                        "merchant": rng.choice(_MERCHANTS),
                        "category": rng.choice(_CATEGORIES),
                        "amt": f"{rng.lognormvariate(3.0, 1.0):.2f}",
                        "first": "Sample",
                        "last": f"User{i % 100}",
                        "gender": rng.choice(["F", "M"]),
                        "street": "1 Demo Street",
                        "city": "Skopje",
                        "state": "MK",
                        "zip": "1000",
                        "lat": f"{lat:.4f}",
                        "long": f"{long:.4f}",
                        "city_pop": str(rng.randrange(1_000, 1_000_000)),
                        "job": rng.choice(_JOBS),
                        "dob": f"19{rng.randrange(50, 99)}-01-15",
                        "trans_num": f"{self._seed:04x}{i:028x}",
                        "unix_time": str(int(ts.timestamp())),
                        "merch_lat": f"{lat + rng.uniform(-0.5, 0.5):.6f}",
                        "merch_long": f"{long + rng.uniform(-0.5, 0.5):.6f}",
                        "is_fraud": "1" if rng.random() < self._fraud_rate else "0",
                    }
                )
