# Transaction Fraud-Detection Pipeline — Checkpoint 1

Lambda-architecture serving pipeline for the thesis *"Finding vulnerabilities and
preventing fraud in modern LLM-based agentic commerce"* (subject: **Concepts of
Big Data**). This milestone (M0–M1, FR-1…FR-7 of [PRD.md](PRD.md)) replays card
transactions as a Kafka stream and lands them in a Hadoop/Hive batch layer;
detection (M2+) follows after the next professor consultation.

```
CSV ─► Producer (Python) ─► Kafka `transactions` ─► Spark Structured Streaming
        50 tx/s / --speedup     │                     ├─ malformed ─► `transactions-dlq`
        envelope + re-stamp     │                     ├─ per-category volumes (console)
                                │                     └─ parquet ─► HDFS /data/raw/transactions/dt=…
                                │                                        │
                                │                              Hive external table + views
                                │                              (horizontal dt / vertical
                                │                               feature-vs-label split)
                                │                                        │
                                └── UIs :9870 :8180 :10002 ◄──  Spark batch summary job
```

## Prerequisites

- Docker with ≥ 8 GB RAM allocated (Docker Desktop or colima)
- [uv](https://docs.astral.sh/uv/) and Python ≥ 3.12
- A JDK 17 for local Spark tests (`brew install openjdk@17`)
- Optional: the [Sparkov dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
  as `data/raw/sparkov/fraudTrain.csv` / `fraudTest.csv`. Without it, every
  command falls back to a deterministic sample generator — nothing else changes.

## Quickstart (FR-7)

```bash
uv sync                 # install
make test               # unit suite (TDD)
make up                 # Kafka + HDFS + Hive + Spark (first run pulls/builds images)
make smoke              # M0 gate: write+read each system
make demo               # end-to-end: produce → stream → HDFS → Hive → batch summary
make down               # stop (volumes survive); make clean-volumes to wipe
```

Individual pieces: `make produce RATE=500`, `make stream`, `make init-warehouse`,
`make hive-queries`, `make batch-summary START=2026-07-01 END=2026-07-31`.
`make help` lists everything.

## Detection (M2–M3, provisional pending professor consultation)

```bash
make backfill        # CSVs → Hive with ORIGINAL 2019–2020 dates (time-split prereq)
make train           # GBT + class weights; prints AUC-PR/AUC-ROC/precision@k on the
                     # held-out 2020-H2 period; saves model+threshold to HDFS
make stream-score    # speed layer + live scoring → fraud-scores topic (FR-10)
make produce RATE=200 ARGS="--limit 5000"          # feed it (2nd terminal)
make batch-score START=2026-07-12 END=2026-07-12 COMPARE=1   # FR-11 consistency
```

Detection design (locked after the model-scoping discussion):
- **Spark ML GBTClassifier** — native pipeline, no executor dependencies.
- **Stateless per-event features** (log-amount, haversine customer↔merchant
  distance, hour, day-of-week, age at transaction, log city-pop): both modes
  compute them from the same code (`fraudpipe/ml/features.py`), which is what
  makes FR-11's exact stream/batch agreement provable.
- **Leakage-free time split**: train 2019-01→2020-05, validation 2020-05→2020-06-21
  (threshold selection), test 2020-06-21→2020-12-31 — the dataset's own
  fraudTrain/fraudTest boundary. Class imbalance via balanced `weightCol`.
- **One scorer, two modes**: `TransactionScorer` is loaded by both
  `ScoringStreamJob` (a subclass of the Checkpoint-1 streaming job) and
  `BatchScoringJob`; the consistency check reads the stream's own Kafka output
  back and diffs predictions.
- ULB `creditcard.csv` benchmark deferred to the evaluation chapter.

## Context-enriched mode (PRD v2)

```bash
make build-profiles   # per-card context from train-period history → HDFS
make train-v2         # v2 model (velocity + profile features) + v1-vs-v2 report
make shap             # SHAP explainability for both models
make stream-score-v2  # enriched live scoring → fraud-scores-enriched topic
```

Design (see [docs/PRD_V2.md](docs/PRD_V2.md)): the v1 model and the batch
consistency guarantee stay untouched; a second model adds trailing-24h
spending velocity (identical definition in training and stream — proven by
test) and customer-profile features (favourite categories, known merchants,
home-location distance, personal amount z-score, online-affinity). Profiles
are served two ways from one store: broadcast join for the stream, mock
endpoint `GET /profile/{hash}` + inspector panel in the console for humans.

## Documentation

- **[docs/PRD_V2.md](docs/PRD_V2.md)** — extension PRD (professor consultation 2026-08-05): velocity feature, SHAP explainability, context-enriched live scoring.
- **[docs/SPECIFICATION.md](docs/SPECIFICATION.md)** — full technical specification: architecture, every technology explained, ML methodology, Q&A prep.

## Demo console (presentation UI)

```bash
make ui     # → http://localhost:8500
```

A FastAPI + Jinja + htmx control panel for presenting the pipeline without a
terminal: stack-health badges (with links to the built-in HDFS/Spark/HS2 UIs),
buttons for ingestion/backfill, both speed-layer modes (start/stop), training,
batch summary and the FR-11 consistency run — plus live feeds of the
`fraud-scores` topic, the dead-letter queue, and the model's evaluation table.

Design principle: **every button runs the exact documented `make` target as a
tracked subprocess and displays that command on its card** — the UI is a face
on the real pipeline, not a parallel implementation. htmx is vendored locally
(`src/fraudpipe/ui/static/`), so the console works offline.

## Where each subject topic is exercised (NFR-6)

| Subject topic | Where in this project |
|---|---|
| Kafka / streaming ingestion | `fraudpipe.producer` → topic `transactions` (6 partitions, keyed by card hash) |
| Spark Structured Streaming | `fraudpipe/streaming/job.py`: parse/validate, DLQ, windowed aggregates, checkpointed sinks |
| HDFS | Custom image from the official Hadoop 3.3.6 distribution (`docker/hdfs/`); parquet under `/data/raw/transactions` |
| Hive | Hive 4.1 metastore + HiveServer2; external table over HDFS parquet (`fraudpipe/warehouse/ddl.py`) |
| Horizontal partitioning | `PARTITIONED BY (dt DATE)` — one HDFS directory per day; pruning shown in `scripts/partitioning_queries.sql` |
| Vertical partitioning | `v_transaction_features` vs `v_transaction_labels` views; label isolation also enforced in code (NFR-5) |
| Spark batch / MapReduce concepts | `fraudpipe/batch/summary.py`: distributed aggregation over Hive partitions |
| Lambda architecture | Speed layer (streaming) + batch layer (HDFS/Hive) fed from one Kafka log |
| Volume / velocity | Producer sustains ≥ 500 tx/s (NFR-2); `--speedup` compresses two years of data |

## Design notes

- **OOP:** abstraction (`TransactionSource`, `MessageSink`, `Pacer`, `SparkJob` ABCs),
  encapsulation (validated domain objects; private state behind properties),
  inheritance (`SparkovCsvSource`, `KafkaSink`, `TransactionStreamJob`/`BatchSummaryJob`),
  polymorphism (any source × any sink × any pacer; `ChaosSink` decorator corrupts
  payloads to exercise the DLQ).
- **Agentic readiness (G3):** every Kafka message carries the `agentic` envelope
  block (`human_present`, `agent_id`, `protocol`, `mandate_id`, …), defaulted for
  human transactions in Checkpoint 1, so M4's agentic fraud injection needs no
  schema rework.
- **Label isolation (NFR-5):** `is_fraud` reaches the raw store for future training,
  but `EnvelopeSchema.scoring_projection()` and the feature view are the only
  read paths for scoring — neither exposes the label.
- **Tests:** `tests/unit` (TDD suite, no Docker), `tests/integration`
  (testcontainers Kafka round-trip), `make smoke` + `make demo` (live stack).

## Deviations from the PRD (documented trade-offs)

| PRD said | We do | Why |
|---|---|---|
| `apache/hadoop` image | Custom thin image from the official Apache tarball | Hub images are amd64-only → unusably slow under qemu on Apple Silicon |
| Hive 4.x "or 3.1.x" | Hive 4.1 + Spark's metastore client pinned to 3.1.3 | Spark 3.5's bundled 2.3.9 client can't speak to a Hive 4 metastore (`get_table` removed) |
| Python 3.11 | Python 3.12 locally / the Spark image's Python in-cluster | Verified working with PySpark 3.5.8; job code stays 3.10-compatible |

## Troubleshooting

- **testcontainers fails under colima:** handled in `tests/conftest.py`
  (`TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE=/var/run/docker.sock`).
- **Port 8180/9870 busy:** adjust the published ports in `docker-compose.yml`;
  nothing in the pipeline depends on host ports except the producer (9092).
- **First `make stream`/`make batch-summary` is slow:** Maven resolves the Kafka
  connector / metastore client jars once into the `ivy_cache` volume.
