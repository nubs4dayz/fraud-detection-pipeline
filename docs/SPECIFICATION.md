# Technical Specification — Transaction Fraud-Detection Pipeline

A complete explanation of how this system works: the architecture, every
technology in it, the data flow byte-by-byte, the ML methodology, and the
engineering decisions (including the ugly compatibility ones). Written for
an engineer comfortable with ML who has not built data pipelines before.

Companion documents: `PRD.md` and `docs/PRD_V2.md` (requirements),
`README.md` (runbook + subject-topic mapping).

---

## 1. The problem shape and the architecture answer

**Workload:** an unbounded stream of card transactions that must be (a)
scored for fraud within seconds of occurring, and (b) accumulated into a
historical store for training, analytics, and audit. These are two different
computational regimes:

- **Low latency, per-event, incremental state** → a *streaming* system.
- **High throughput, full-history scans, joins, training** → a *batch* system.

**Lambda architecture** answers by running both against the same immutable
event log:

```
                        ┌──────────► SPEED LAYER ──► live scores (seconds)
 producers ──► Kafka ───┤            (Spark Structured Streaming)
                        └──────────► BATCH LAYER ──► warehouse, training,
                                     (HDFS + Hive + Spark batch)   reports (minutes)
```

The alternative, *kappa architecture*, does everything as streaming and
reconstructs history by replaying the log. We chose lambda because the batch
layer (HDFS/Hive/Spark-batch) is exactly the Hadoop-ecosystem content of the
course, and because the professor's requirement — detection in a stream mode
*and* a batch mode — maps 1:1 onto the two layers.

**Key invariant of this implementation:** both layers run *the same code*
for anything that must agree (schema definitions, feature engineering, the
model scorer). Stream/batch consistency is therefore structural, not a
property you hope holds after testing.

## 2. Data

**Sparkov** (Kaggle `kartik2112/fraud-detection`): 1,852,394 simulated card
transactions, 2019-01-01 → 2020-12-31, ~1,000 customers × 800 merchants,
labeled `is_fraud` (prevalence **0.521 %** — measured in our warehouse after
ingestion, matching the published figure). Raw interpretable fields:
timestamp, card number, merchant, category, amount, customer geo + home
demographics, merchant geo.

Why simulated data: no public dataset of real card transactions with raw
features exists (privacy), and no dataset of *agentic* transactions exists
at all. The thesis bet, agreed with the professor: build the detection
substrate on human card data; the machinery transfers.

### 2.1 The wire envelope

Every Kafka message is a JSON envelope (defined in
`fraudpipe/domain/envelope.py`, schema-versioned):

```json
{
  "schema_version": 1,
  "event_id": "uuid4 — unique per message",
  "produced_at": "2026-07-12T10:00:00+00:00",
  "transaction": {
    "trans_num": "...", "ts": "...", "cc_num_hash": "sha256(cc_num)",
    "merchant": "...", "category": "...", "amt": 42.17,
    "lat": ..., "long": ..., "merch_lat": ..., "merch_long": ...,
    "city_pop": ..., "job": "...", "dob": "...", "is_fraud": 0
  },
  "agentic": {
    "human_present": true, "agent_id": null, "protocol": null,
    "mandate_id": null, "mandate_hash": null, "intent_scope": null
  }
}
```

Three deliberate properties:

1. **The raw card number never crosses the wire** — only its SHA-256. The
   hash is deterministic, so per-customer aggregation and Kafka partitioning
   still work.
2. **The `agentic` block** (AP2/ACP/UCP/x402 vocabulary: mandates, intent
   scope) is carried from day one, null-defaulted. When agentic scenarios
   are simulated later, nothing about the pipeline changes.
3. **The label rides along** (`is_fraud`) because the raw store feeds
   training — but scoring paths are code-level prevented from reading it
   (see §7.4).

## 3. Apache Kafka — the event log

**What it is:** a distributed, append-only, partitioned log. Producers append
records to *topics*; consumers read at their own pace by *offset* (position
in the log). Nothing is deleted on read — retention is time-based (7 days
here), so the same events can be re-consumed for demos, reprocessing, or a
second consumer (that's what makes lambda cheap: both layers read one log).

**Our topics** (created by the one-shot `kafka-init` container):

| Topic | Partitions | Content |
|---|---|---|
| `transactions` | 6 | producer output, the source of everything |
| `transactions-dlq` | 3 | payloads that failed schema validation |
| `fraud-scores` | 3 | v1 stream-mode model output |
| `fraud-scores-enriched` | 3 | v2 context-enriched stream output (§12) |

(A fifth topic, `smoke-test`, may exist on the broker — it's the scratch
topic the smoke test uses for its produce/consume round-trip; not part of
the pipeline.)

**Partitions and ordering:** a topic is split into partitions for
parallelism; ordering is guaranteed only *within* a partition. Records are
assigned to partitions by hash of their **key**. We key by `cc_num_hash`, so
all transactions of one card land in one partition in order — the property
per-customer velocity features would need later.

**KRaft:** Kafka's built-in Raft-based consensus (Kafka 3.9.2). Older
deployments needed a ZooKeeper cluster just for broker metadata; KRaft
removes that entire component — one broker container, no ZooKeeper.

**Listeners:** the broker advertises two addresses — `localhost:9092` for
host clients (our producer) and `kafka:19092` for containers (Spark). This
dual-listener setup is required because "the broker's address" differs
depending on which network namespace you ask from.

**Producer reliability:** the producer sets `acks=all` +
`enable.idempotence=true` — retries cannot create duplicates, writes are
acknowledged by the broker. Combined with Spark's checkpointing (§5.3) the
pipeline is effectively exactly-once from CSV to warehouse.

## 4. The batch layer: HDFS, Parquet, Hive

### 4.1 HDFS

The Hadoop Distributed File System: one **NameNode** holds the filesystem
tree and block locations (metadata only); **DataNodes** store the actual
blocks. Files are split into large blocks (128 MB default), each replicated
across DataNodes (replication=1 here — single machine). Clients ask the
NameNode where a file's blocks live and then stream from DataNodes directly.

Everything durable lives here: raw transactions
(`/data/raw/transactions/dt=…`), the trained model (`/models/gbt` +
`/models/gbt_meta`), batch score outputs (`/data/scores/batch`).

*Engineering note:* the official `apache/hadoop` Docker images are
amd64-only, which on Apple Silicon means qemu emulation — the NameNode never
finished booting. `docker/hdfs/Dockerfile` builds a thin image from the
official Apache **aarch64 binary tarball** instead; same distribution,
native speed.

### 4.2 Parquet

The storage format for everything analytical. Parquet is **columnar**: values
of one column are stored together, compressed together, with min/max
statistics per chunk. Consequences:

- A query touching 3 of 24 columns reads ~3/24 of the bytes.
- Homogeneous columns compress far better than row-wise JSON/CSV.
- Schema and types travel with the file (self-describing).

The speed layer's raw sink writes Parquet; Hive reads the same files in
place; Spark batch reads them through Hive. One copy of the data, three
access paths.

### 4.3 Hive

Hive gives SQL over files in HDFS. Two services:

- **Metastore** (port 9083, thrift): a catalog mapping table names →
  schemas, formats, HDFS locations, and the partition list. Its own state
  sits in an embedded Derby database on a Docker volume.
- **HiveServer2** (port 10000): accepts SQL (JDBC/`beeline`), plans and
  executes queries.

Our table is **EXTERNAL**: Hive does not own or move the data, it just
overlays schema onto the Parquet directories that Spark writes
(`fraudpipe/warehouse/ddl.py` generates the DDL). Dropping the table would
leave the files untouched.

**Horizontal partitioning** — `PARTITIONED BY (dt DATE)`: each date is a
directory (`…/dt=2020-06-21/`). A query with `WHERE dt BETWEEN …` opens only
matching directories (*partition pruning*) — this is the mechanism that
makes "score June 2020" cheap against a multi-year store. 731 partitions
exist after backfill (730 days of 2019–2020 + demo dates).

**Vertical partitioning** — views splitting columns:
`v_transaction_features` (no label) vs `v_transaction_labels`
(key + label). Training joins them; scoring paths get a view where
`is_fraud` *does not exist*.

**Partition discovery** — Spark writes new date directories directly to
HDFS, behind the metastore's back. `MSCK REPAIR TABLE` scans the location
and registers unknown partitions. The batch scoring job runs it before
reading, otherwise fresh streaming output is invisible to SQL.

## 5. Apache Spark — both engines

Spark is a distributed compute engine. One **driver** (your program) builds
a lazily-evaluated plan over **DataFrames**; the plan executes as parallel
**tasks** on **executors** provided by a cluster manager. We run Spark
**standalone**: a master (port 8180 UI) and one worker (4 cores/4 GB)
in containers. Jobs are submitted from inside the compose network with
`spark-submit` (every `make stream/train/batch-*` target does this).

Key mental model for an ML engineer: a DataFrame is not data, it's a plan.
`df.filter(...).groupBy(...).agg(...)` builds a DAG; only an *action*
(`count()`, `write`, `collect()`) triggers distributed execution. Wide
operations (groupBy, join) require a **shuffle** — repartitioning data
across executors by key.

### 5.1 Spark batch (the batch layer's engine)

Used by four jobs (`fraudpipe/batch/`, `fraudpipe/ml/`):

- **Backfill** — reads the CSVs, applies the same transformation the
  streaming path applies per-event (sha256 hashing, typed casts, envelope
  defaults) as set-based column expressions, writes Parquet partitioned by
  the **original** event dates. This exists because training needs the
  2019–2020 timeline, while streaming replay re-stamps time to "now".
- **Training** — see §6.
- **Batch summary** — aggregates over a partition range (fraud rate,
  volumes, amount quantiles).
- **Batch scoring** — loads the model, scores a partition range, optionally
  verifies consistency against the stream's output (§7.3).

Spark reads the Hive metastore for table resolution
(`spark.table("fraud.transactions_raw")`) — see §8 for the version
compatibility trap.

### 5.2 Spark Structured Streaming (the speed layer's engine)

Structured Streaming treats a stream as an unbounded DataFrame processed in
**micro-batches**: every trigger interval (5 s here), the engine reads the
new Kafka offsets, runs the same DataFrame plan over that slice, and commits
outputs + progress atomically. You write streaming code that is nearly
identical to batch code — which is exactly what makes our stream/batch reuse
possible.

The streaming job (`fraudpipe/streaming/job.py`) runs four concurrent
queries off one Kafka source:

1. **Raw sink** — valid events → Parquet, partitioned by `dt` (the batch
   layer's input).
2. **DLQ** — payloads failing schema validation (unparseable JSON *or*
   missing required fields) → `transactions-dlq`, original bytes preserved.
3. **Volumes** — per-category, per-1-minute-window counts/sums over **event
   time** with a 2-minute **watermark** (the declaration of how late an
   event may arrive before its window is finalized — the fundamental
   streaming-aggregation concept).
4. *(scoring mode only)* **Scores** — label-free projection → model →
   `{event_id, score, is_fraud_pred, latency_ms}` → `fraud-scores`.

The scoring job is a subclass that adds query 4 (template-method pattern);
mode selection is which class you submit.

### 5.3 Fault tolerance

Each streaming query has a **checkpoint directory** (Docker volume,
`/checkpoints/stream/…`) storing which Kafka offsets are fully processed and
committed. Kill the job at any point, restart it, and it resumes from the
checkpoint — no loss, no reprocessing of committed batches. Two operational
lessons encoded in the compose file:

- Kafka's log dir defaults to container-`/tmp`; without pinning
  `KAFKA_LOG_DIRS` to a volume, a recreated broker loses data the
  checkpoints still reference and Spark aborts (`failOnDataLoss`).
- Checkpoints and the broker log must be wiped *together*
  (`make clean-volumes`) or not at all.

## 6. The ML subsystem (`fraudpipe/ml/`)

### 6.1 Features — deliberately stateless

Six per-event features + one categorical, computed by `FeatureEngineer`:

| Feature | Definition | Signal |
|---|---|---|
| `log_amt` | ln(1+amount) | fraud skews to unusual amounts |
| `geo_km` | haversine(customer, merchant) | distance anomaly |
| `hour`, `day_of_week` | from event time | fraud is nocturnal in this dataset |
| `age_years` | (ts − dob)/365.25 | demographic prior |
| `log_city_pop` | ln(1+city population) | urban/rural prior |
| `category` | StringIndexer → index | merchant-category prior |

**Why stateless only** (no per-card velocity/aggregate features): the
requirement that stream and batch scoring agree *exactly*. Stateful features
computed incrementally in a stream and set-wise in batch drift apart in edge
cases (late events, window boundaries). Statelessness makes agreement
provable — the accepted cost is model strength. This is a documented v1
trade-off, not an oversight; the natural upgrade is a frozen as-of feature
store joined identically by both modes.

### 6.2 Training

`TrainingJob` composes single-responsibility classes:

- **TimeSplitter** — train < 2020-05-01 ≤ validation < 2020-06-21 ≤ test.
  Chronological, because a random split leaks future card behavior into
  training and inflates every metric. The test boundary matches the
  dataset's own fraudTrain/fraudTest split.
- **ClassWeighter** — `weight = n_neg/n_pos` on positives (≈191), 1.0 on
  negatives; the GBT optimizes weighted loss. Chosen over undersampling to
  keep all 1.16 M training rows.
- **FraudModelPipeline** — Spark ML `Pipeline`: StringIndexer(category) →
  VectorAssembler(7 features) → `GBTClassifier` (50 iterations, depth 5,
  seeded). Native Spark ML, so the model runs in executors with zero extra
  dependencies (the PRD flags XGBoost-in-executors as an integration risk;
  tree ensembles are SOTA on this dataset family either way).
- **ThresholdSelector** — max-F1 over a threshold grid on the *validation*
  scores → **0.96**, stored beside the model.
- **ModelEvaluator** — metrics on the untouched test period.

### 6.3 Results (held-out 2020-06-21 → 2020-12-31, 557,085 rows)

Current v1 numbers (retrained 2026-08-07 with the SHAP-compatible ordinal
category handling, §12.4 — the earlier categorical-split model scored
AUC-PR 0.783; exact explainability cost ≈ 0.011):

| Metric | v1 | v2 (context) | Reading |
|---|---|---|---|
| **AUC-PR** | **0.772** | **0.838** | primary — vs a 0.0052 random baseline; context uplift +0.066 |
| AUC-ROC | 0.995 | 0.996 | reported for comparability, misleading alone |
| precision@100 | 1.000 | 0.910 | top-100 alerts |
| precision@1000 | 0.944 | 0.978 | alert-budget view |
| recall@1000 | 0.439 | 0.455 | of ~2,152 test frauds (k/P ceiling ≈ 0.465) |

Why AUC-PR is primary: with 0.5 % positives, a classifier can reach
ROC-AUC ≈ 1 while drowning analysts in false positives; precision-recall
space exposes that. This matches the imbalance-preserving evaluation
literature the PRD cites.

Honesty caveat for Q&A: Sparkov fraud patterns are synthetic and easier than
production fraud; the ULB benchmark (deferred) anchors against literature.

## 7. The two serving modes and their consistency

### 7.1 Stream mode

`ScoringStreamJob` loads the persisted `PipelineModel` + threshold once at
startup, then per micro-batch: parse → **label-free projection** → features
→ model → emit `{event_id, score, is_fraud_pred, latency_ms}` to
`fraud-scores`. Latency = score time − `produced_at` (~1–3 s live; large
values are checkpoint-resumed backlog).

### 7.2 Batch mode

`BatchScoringJob` loads *the same artifacts* and scores any Hive partition
range through *the same* `TransactionScorer.score()` call, writing Parquet.

### 7.3 The consistency check

With `--compare-with-stream`, the batch job re-reads `fraud-scores` from
Kafka, joins to its own output on `event_id`, and reports mismatched
predictions and the max score delta. Measured on 3,000 dual-scored events:
**0 mismatches, max delta 0.0** — bit-identical, because both modes execute
the same JVM model on features computed by the same code. Events only one
side scored (e.g. outside the batch date range) are counted separately, not
failed.

### 7.4 Label isolation

`is_fraud` exists in the warehouse (training needs it) but scoring paths
cannot see it: both modes read
`EnvelopeSchema.scoring_projection(df)` — a projection that drops the label
column before features are computed — and the Hive feature view omits the
column entirely. Unit tests assert the model scores a DataFrame in which
`is_fraud` does not exist.

## 8. Version pins and the compatibility fixes (Q&A ammunition)

| Component | Version | Non-obvious fix |
|---|---|---|
| Kafka | 3.9.2 (KRaft) | `KAFKA_LOG_DIRS` pinned to volume (§5.3) |
| Hadoop/HDFS | 3.3.6 | custom arm64 image from Apache tarball (§4.1) |
| Hive | 4.1.0 | Derby moved onto the volume; runs as root (volume ownership) |
| Spark / PySpark | 3.5.8 | image + local pip pinned to the same patch release |
| Spark→Hive client | 3.1.3 via Maven | Spark 3.5 bundles a Hive 2.3.9 client whose thrift call (`get_table`) no longer exists on a Hive 4 metastore; the 3.1.3 client speaks both dialects. Encapsulated in `SparkJob`. |
| Compose network | `fraudpipe-net` | Hive's client rejects hostnames containing `_`; the default network name would be `fraudpipe_default` |
| Python | 3.12 local / image's 3.x in-cluster | pipeline modules stay 3.10-compatible; `setuptools` shims `distutils` for pyspark.ml on 3.12 |

## 9. Code architecture (`src/fraudpipe/`)

```
domain/      Transaction, TransactionEnvelope, AgenticContext — validated,
             encapsulated wire objects; sha256 hashing; InvalidTransactionError
producer/    TransactionSource(ABC) → SparkovCsvSource
             MessageSink(ABC) → KafkaSink | ConsoleSink | ChaosSink(decorator)
             Pacer(ABC) → FixedRatePacer | SpeedupPacer
             ReplayProducer (injected clock/sleeper → deterministic tests)
streaming/   EnvelopeParser/SinkEnricher/VolumeAggregator (pure DataFrame
             transforms), TransactionStreamJob → ScoringStreamJob (subclass)
warehouse/   WarehouseDDL — Hive DDL derived from EnvelopeSchema (single
             source of truth for the feature/label column split)
batch/       backfill, summary, score, ConsistencyChecker
ml/          FeatureEngineer, TimeSplitter, ClassWeighter, FraudModelPipeline,
             ModelEvaluator, ThresholdSelector, TransactionScorer
ui/          ManagedJob/JobRegistry (subprocess lifecycle), catalog (wraps
             make targets), inspectors (compose ps / Kafka peek / HDFS meta),
             FastAPI + Jinja + vendored htmx
spark_job.py SparkJob(ABC) — session construction, Hive client fix, template
             method execute()/run()
```

OOP pillars, where they carry weight: **abstraction** (the ABCs above),
**encapsulation** (domain objects validate on construction; private state
behind properties), **inheritance** (`ScoringStreamJob` extends the base
stream job by one sink; jobs share `SparkJob`), **polymorphism** (any
source × sink × pacer composes; `ChaosSink` decorates any sink to corrupt
payloads for DLQ demos).

**Testing:** 114 unit tests written test-first (TDD, red→green per
behavior) — domain, producer (fake clock), DataFrame transforms on
local-mode Spark, a real GBT fit on synthetic separable data, UI engine on
real subprocesses; plus a testcontainers integration test round-tripping the
producer through a real Kafka broker, `make smoke` (7 write/read checks
against the live stack) and `make demo` end-to-end. `mypy --strict` is a
zero-error gate over all 60 files.

## 10. Measured non-functional properties

- **Throughput:** producer sustains ~500 tx/s to the broker (pacing-limited,
  not I/O-limited); the stream keeps up without unbounded lag.
- **Latency:** produce→score ~1–3 s at a 5 s micro-batch trigger (budget: 5 s
  p95). `latency_ms` has 1-second granularity (unix_timestamp based).
- **Recovery:** kill/restart of any streaming job resumes from checkpoints
  with zero loss (demonstrated); full `docker compose down/up` preserves
  warehouse, metastore, model, and topics.
- **Ingestion integrity:** 10,000 produced → 10,000 in Hive → fraud rate of
  the slice equal to a direct file-level count (0.47 %).

## 11. Likely professor questions, short answers

- **Why is recall@1000 so much lower than precision@1000?** It's bounded:
  recall@k ≤ k/P, and the test period has ~2,152 frauds, so recall@1000 can
  never exceed 0.465. The model's 0.434 is 93 % of that ceiling — the same
  93 % as its precision@1000, because both count the same 934 true frauds in
  the top 1,000. Raising the budget k (or lowering the threshold) buys more
  recall at the cost of precision; AUC-PR summarizes that whole trade-off.
- **Why lambda and not kappa?** Batch layer = the course's Hadoop content;
  the two required detection modes map onto the two layers; kappa would
  reimplement training/history atop the stream for no course benefit.
- **Why Kafka at all — why not write straight to HDFS?** Decoupling and
  replay: multiple independent consumers at their own pace (speed layer now,
  more later), buffering under burst, and an immutable audit log — the
  natural home of the thesis's non-repudiation story.
- **Exactly-once or at-least-once?** Producer→broker: idempotent.
  Broker→parquet: Spark checkpoints + deterministic file naming make the
  raw sink effectively exactly-once. Broker→Kafka sinks (DLQ/scores):
  at-least-once (duplicates possible on crash-retry; consumers key on
  `event_id`).
- **Why is `dt` a partition column and not just a field?** Partition values
  are directory names, not stored per row — pruning skips whole directories
  at planning time. A `WHERE` on an ordinary column still scans every file.
- **Why did you hash the card number — and why unsalted?** The raw PAN never
  leaves the producer. Deterministic hashing preserves per-card grouping and
  partitioning. Salting per-event would destroy those; a keyed HMAC with a
  managed secret is the production-grade upgrade and a one-line change.
- **What breaks first at 100× volume?** The single Kafka broker and the
  1-worker Spark cluster — both scale horizontally by config (partitions
  are already 6). The real redesign point is the NameNode's small-files
  pressure from 5-second micro-batches; the standard fix is compaction jobs
  or longer triggers.
- **Why does training read from Hive rather than the CSVs?** The requirement
  is that the warehouse is the system of record (and the course content);
  backfill exists precisely to make the warehouse historically complete.
- **What's agentic about any of this?** The envelope carries the
  mandate/agent vocabulary of AP2/UCP/x402 from day one; M4 injects attack
  patterns from the literature (mandate replay → duplicate transactions,
  intent-scope violation → out-of-mandate amounts) and asks which are
  detectable at the transaction layer — the thesis's original contribution.

## 12. PRD v2: context-enriched stream scoring, velocity & SHAP

Added after the 2026-08-05 consultation (see `docs/PRD_V2.md` for the full
design rationale). Three capabilities, layered onto everything above without
touching it — the v1 model, batch mode, and the FR-11 bit-identical
consistency demo are unchanged.

### 12.1 Velocity — one definition, two executions

`amt_24h` = sum of a card's transaction amounts in `[t − 24 h, t)` —
strictly before the event, so the feature can never see itself.
`VelocityFeature` computes it two ways: a time-range window function for
training (point-in-time correct over 2019–20), and a per-micro-batch join
against the raw parquet store for the live stream (pruned to two date
partitions; intra-batch predecessors included). A unit test proves the two
executions produce identical values on identical data — the same
philosophy as FR-11, applied to a stateful feature.

### 12.2 Profiles — a slowly-changing dimension, served two ways

`ProfileBuilder` derives one profile per card from **train-period data
only** (top categories with shares, known merchants, median home location,
amount mean/std, online share, history size) → parquet + JSON in HDFS.
The enriched stream broadcast-joins the parquet (the idiomatic enrichment
pattern); the console serves the same JSON per card at
`GET /profile/{cc_num_hash}` and renders it in a profile-inspector panel.
Unknown cards degrade to neutral defaults + `profile_missing = 1`.

### 12.3 The v2 model

`EnrichedFeatureEngineer` = the seven v1 features + nine context features,
including the professor's distance correction: `geo_km_physical` zeroes
distance for online (`*_net`) purchases, and `home_km` measures the
merchant against the profile's home rather than the transaction GPS.
`TrainingV2Job` reuses the v1 split/weighting/threshold machinery verbatim
and evaluates BOTH models on the identical test rows — the v1-vs-v2 table
in the console is a controlled experiment where features are the only
variable. The enriched stream mode (`EnrichedScoringStreamJob`,
foreachBatch) scores with v2 and publishes to `fraud-scores-enriched`;
v1 stream/batch modes are untouched.

### 12.4 SHAP

`shap.TreeExplainer` reads the Spark GBT's trees directly (driver-side,
seeded ~2k-row test sample, both models) → mean |SHAP| per feature → JSON
→ console bar charts. One engineering consequence: shap cannot parse
Spark's `CategoricalSplit` nodes, so the pipeline casts the category index
to a plain double via `SQLTransformer` (ordinal splits on a
frequency-ordered index) — both models were retrained under this shape,
which is why metrics may differ in later decimals from earlier reports.
Live numbers always come from the console's evaluation panels.

### 12.5 Measured results and the SHAP verdict

v2 lifts AUC-PR from 0.772 to **0.838** (+0.066) on the identical held-out
period — the context features genuinely help. SHAP agrees: `amt_24h_log`
(the professor's velocity feature) ranks **second** in v2 (mean |SHAP|
0.35, behind only log-amount), with `amt_zscore` and `online_affinity_gap`
also contributing; and v1's `geo_km` is nearly dead (0.0014) — empirical
confirmation of the professor's distance skepticism.

One production lesson formalized along the way: score payloads now carry
the **model identity**, because scores in Kafka outlive model retrains —
the consistency check compares only same-generation scores and reports
older ones as `stale_model_scores` rather than false disagreements.

### 12.6 Demo-replay caveat (expected behaviour)

Replay compresses months of a card's history into minutes, so the live
24 h velocity window contains far more spending than any real day — v2
scores skew high during demos. This is narratable, not broken: "watch the
velocity feature react as we compress a month into a minute." The honest
v1-vs-v2 comparison is the offline evaluation on the 2020 test period.
