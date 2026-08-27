# PRD — Transaction Fraud-Detection Pipeline for LLM-Based Agentic Commerce

| | |
|---|---|
| **Thesis** | Finding vulnerabilities and preventing fraud in modern LLM-based agentic commerce |
| **Subject** | Concepts of Big Data (Master's) |
| **Author** | Andrej Jankov |
| **Status** | Draft v1 — starting point for implementation, to be revisited after professor consultations |
| **Date** | 2026-07-06 |

---

## 1. Background & Motivation

### 1.1 Thesis context

2025–2026 saw the emergence of a full protocol stack for **agentic commerce** — LLM-based agents autonomously discovering products, negotiating, and paying on behalf of humans:

- **AP2 (Agent Payments Protocol)** — Google, announced 2025-09-16. Extends A2A and MCP. Trust model built on cryptographically signed **Mandates** (Intent Mandate → Cart Mandate) backed by verifiable credentials, producing a non-repudiable audit trail designed around *authorization, authenticity, accountability*.
- **UCP (Universal Commerce Protocol)** — Google + Shopify, Etsy, Wayfair, Target, Walmart; endorsed by Visa, Mastercard, Stripe, Adyen, Amex. Transports over plain APIs, A2A, and MCP; compatible with AP2 for payments; tokenized payments + cryptographic proof of user consent.
- **ACP (Agentic Commerce Protocol)** — OpenAI/Stripe's checkout protocol for agent-initiated purchases.
- **x402** — Coinbase's HTTP-402-based machine-to-machine payment protocol combining synchronous HTTP authorization with asynchronous blockchain settlement.
- **Transport layer:** **MCP** (agent ↔ tools) and **A2A** (agent ↔ agent).

The academic security literature on this stack is young but concrete, and forms the threat-model foundation for the thesis:

- **SoK: Security of Autonomous LLM Agents in Agentic Commerce** (arXiv:2604.15367) — five threat dimensions (agent integrity, transaction authorization, inter-agent trust, market manipulation, regulatory compliance), 12 cross-layer attack vectors, and the finding that current agent-payment protocols leave **transaction-authorization gaps**.
- **Five attacks on x402** (arXiv:2605.11781) — empirically validated attack classes: replay/idempotency (duplicate-grant rate = n without idempotency keys), settlement-path inconsistency, header/proxy confusion, CDN cache leakage, and Sybil-based agent-selection bias (up to 71.8% under metadata manipulation).
- **MCP threat modeling** (arXiv:2603.22489) — STRIDE/DREAD analysis: 57 threats across 5 components; **tool poisoning** (malicious instructions in tool metadata) among the top-rated threats; 5 of 7 production MCP clients pass server-provided tool metadata to the LLM unvalidated.
- **Agent communication protocol survey** (arXiv:2506.19676) — taxonomy of 19 protocols (incl. MCP, A2A) across a 3-layer communication architecture, with per-layer security risks.

### 1.2 The data problem and the professor's guidance

**No public dataset of agentic transactions exists** (confirmed by the research sweep). The professor's directive: build the fraud-detection system on **human-made card transactions**, on the assumption that the same statistical machinery will largely transfer to agentic transactions once such data exists.

**Checkpoint 1** (agreed with the professor): a producer/consumer **pipeline that serves transactions**. Detection (trained or pretrained model, in **stream** and **batch** modes) follows after the next consultation.

### 1.3 Subject-alignment constraint

The implementation must exercise the technologies from the *Concepts of Big Data* subject content: **Hadoop (HDFS, YARN, MapReduce concepts), Apache Spark, Hive**, horizontal/vertical partitioning, and scalable-analysis architecture. This constraint drives the architecture choice (§4).

---

## 2. Goals & Non-Goals

### Goals

1. **G1 — Transaction-serving pipeline (Checkpoint 1):** a Kafka producer that replays a realistic card-transaction dataset as a stream, and consumers that feed both a speed layer and a batch layer (lambda architecture).
2. **G2 — Dual-mode fraud detection (Checkpoint 2, post-consultation):** a trained classical ensemble (XGBoost / Random Forest) scoring transactions in (a) Spark Structured Streaming mode and (b) Spark batch mode over Hive tables.
3. **G3 — Agentic readiness:** every transaction carries an **agentic envelope** (optional metadata: agent/protocol/mandate fields) so the pipeline and schema require no rework when agentic scenarios are introduced.
4. **G4 — Thesis substance:** the system design is explicitly mapped to the agentic-commerce threat taxonomy (SoK dimensions), so the pipeline is presented as the *detection substrate* for agentic fraud, not merely a generic card-fraud demo.

### Non-Goals (for now)

- Implementing AP2/ACP/UCP/x402 protocol flows or real agent frameworks (later thesis phases may simulate them).
- Real-money or production payment integration.
- Distributed multi-node cluster deployment; everything runs on one machine via Docker Compose.
- Deep-learning / graph-neural-network detectors (literature shows tree ensembles are SOTA on the chosen datasets; DL is out of scope unless the professor requests it).
- Dashboards / visualization tooling (subject mentions it; kept as a stretch milestone M5).

---

## 3. Data

### 3.1 Primary dataset — Sparkov (Kaggle `kartik2112/fraud-detection`)

Simulated card transactions from the open-source **Sparkov** generator: ~1.8M transactions, 1,000 customers × 800 merchants, 2019-01-01 → 2020-12-31, labeled `is_fraud`. Chosen because it has **raw, interpretable fields** — ideal for realistic streaming replay, feature engineering, and Hive partitioning:

`trans_date_trans_time, cc_num, merchant, category, amt, first, last, gender, street, city, state, zip, lat, long, city_pop, job, dob, trans_num, unix_time, merch_lat, merch_long, is_fraud`

The generator itself (`github.com/namebrandon/Sparkov_Data_Generation`) is available if more volume or custom distributions are needed.

### 3.2 Benchmark dataset — ULB/Kaggle `creditcard.csv`

284,807 transactions, 0.172% fraud, PCA-anonymized features V1–V28. **Not** streamed through the pipeline; used only to benchmark the trained model against the literature (it appears in 72.7% of imbalance-preserving studies, so it anchors the evaluation chapter).

### 3.3 Canonical message schema (JSON over Kafka)

Each Kafka message wraps the raw transaction in an envelope with agentic fields, **null/defaulted in Checkpoint 1**:

```json
{
  "schema_version": 1,
  "event_id": "uuid",
  "produced_at": "2026-07-06T12:00:00Z",
  "transaction": {
    "trans_num": "...", "ts": "2026-07-06T11:59:58Z", "cc_num_hash": "...",
    "merchant": "...", "category": "...", "amt": 42.17,
    "lat": 41.99, "long": 21.43, "merch_lat": 42.0, "merch_long": 21.4,
    "city_pop": 500000, "job": "...", "dob": "1990-01-01",
    "is_fraud": 0
  },
  "agentic": {
    "human_present": true,
    "agent_id": null,
    "protocol": null,          // "AP2" | "ACP" | "UCP" | "x402" | null
    "mandate_id": null,
    "mandate_hash": null,
    "intent_scope": null       // future: what the Intent Mandate authorized
  }
}
```

Rules: labels (`is_fraud`) are carried through the pipeline but **must not be visible to the scoring path** — only to training and evaluation jobs. Timestamps are re-stamped at replay time (original inter-arrival patterns preserved, shifted to "now").

---

## 4. Architecture — Lambda

```
                          ┌──────────────────────────────────────────────┐
                          │                Docker Compose                │
                          │                                              │
 CSV (Sparkov)            │   ┌────────────────────────────────────┐     │
   │                      │   │ SPEED LAYER                        │     │
   ▼                      │   │ Spark Structured Streaming         │     │
 Producer (Python) ──────►│ Kafka topic ──► parse/validate ──►     │     │
  - replay at N tx/s      │ "transactions" │ (M3: model.score)     │     │
  - re-stamp timestamps   │   │            ▼                       │     │
  - envelope wrapper      │   │      topic "scores" / console      │     │
                          │   └────────────────────────────────────┘     │
                          │       │                                      │
                          │       ▼ (streaming sink, Parquet)            │
                          │   ┌────────────────────────────────────┐     │
                          │   │ BATCH LAYER                        │     │
                          │   │ HDFS /data/raw/transactions/       │     │
                          │   │   partitioned by dt=YYYY-MM-DD     │     │
                          │   │        │                           │     │
                          │   │        ▼                           │     │
                          │   │ Hive external tables               │     │
                          │   │   (horizontal partition: date;     │     │
                          │   │    vertical: features vs labels)   │     │
                          │   │        │                           │     │
                          │   │        ▼                           │     │
                          │   │ Spark batch job                    │     │
                          │   │   (M2: train; M3: batch scoring)   │     │
                          │   └────────────────────────────────────┘     │
                          └──────────────────────────────────────────────┘
```

**Why lambda (vs kappa):** the batch layer (HDFS + Hive + Spark batch) is exactly the subject's Hadoop-ecosystem content; the speed layer covers streaming. The two modes required by the professor map 1:1 onto the two layers. Precedents: SCARFF (peer-reviewed Kafka + Spark Streaming pipeline) and `udit-pandey/creditcardfrauddetection` (lambda with Kafka/Spark/Hive/HBase).

### 4.1 Components

| Component | Technology | Responsibility |
|---|---|---|
| Producer | Python (`confluent-kafka`) | Read Sparkov CSV, wrap in envelope, re-stamp timestamps, publish JSON at a configurable rate (default ~50 tx/s, burstable); `--speedup` factor to compress simulated time |
| Message bus | Apache Kafka (single broker, KRaft) | Topic `transactions` (input), topic `fraud-scores` (output); retention long enough to replay demos |
| Speed layer | Spark Structured Streaming (PySpark) | Consume, parse/validate against schema, compute streaming features, (M3) score with the trained model, write to `fraud-scores` + console |
| Raw persistence | Spark streaming sink → HDFS | Parquet files under `/data/raw/transactions/dt=YYYY-MM-DD/` |
| Warehouse | Hive (external tables over HDFS Parquet) | `transactions_raw` partitioned by `dt` (horizontal partitioning); views splitting feature vs. label columns (vertical partitioning) — both are explicit subject topics |
| Batch layer | PySpark batch jobs | (M2) feature engineering + model training from Hive; (M3) batch scoring of a full partition range |
| Orchestration | `docker-compose.yml` + `Makefile` | One-command start; documented resource requirements (~8–16 GB RAM) |

### 4.2 Technology versions (proposed)

Kafka 3.x (KRaft — no ZooKeeper), Spark 3.5.x (PySpark), Hadoop 3.3.x, Hive 4.x (or 3.1.x if image compatibility forces it), Python 3.11. Images: official Apache images throughout — `apache/kafka`, `apache/hadoop`, `apache/hive`, `apache/spark` (Bitnami images avoided: moved to Broadcom's paid catalog in late 2025, free tags frozen). Verify the pinned `apache/spark` tag bundles a suitable Python 3.x for PySpark, else add a thin custom layer. Exact pins decided during M0 spike.

---

## 5. Functional Requirements

**Checkpoint 1 — pipeline (M0–M1)**

- **FR-1** Producer replays the Sparkov dataset to Kafka topic `transactions` as JSON envelopes (§3.3) at a configurable rate and speedup factor; supports `--loop` and deterministic seeds.
- **FR-2** Producer re-stamps event time to wall-clock while preserving relative inter-arrival ordering.
- **FR-3** Streaming consumer (Spark Structured Streaming) parses, schema-validates, and counts/aggregates transactions (e.g., per-category per-minute volumes) with malformed messages routed to a dead-letter topic `transactions-dlq`.
- **FR-4** Streaming sink persists all raw transactions to HDFS as Parquet, partitioned by date.
- **FR-5** Hive external tables expose the HDFS data; a documented set of Hive/Spark SQL queries demonstrates horizontal (date) and vertical (feature/label) partitioning.
- **FR-6** A Spark batch job reads a date range from Hive and produces summary statistics (fraud rate, volume by merchant category, amount distributions) as the batch-mode proof.
- **FR-7** End-to-end demo runs from a clean machine with `docker compose up` + `make demo`, documented in README.

**Checkpoint 2 — detection (M2–M3, after consultation)**

- **FR-8** Batch training job: feature engineering (amount transforms, customer/merchant aggregates, geo-distance customer↔merchant, time-of-day/day-of-week) + XGBoost or Spark ML Random Forest/GBT, with time-based train/test split (no random split — leakage).
- **FR-9** Class imbalance handled explicitly (class weights and/or undersampling experiments); primary metric **AUC-PR**, secondary AUC-ROC, precision/recall@k — reported on both Sparkov and ULB benchmark.
- **FR-10** Stream mode: the streaming job loads the trained model and emits `{event_id, score, is_fraud_pred, latency_ms}` to `fraud-scores`.
- **FR-11** Batch mode: the same model scores an arbitrary Hive partition range; stream vs. batch predictions on identical data must agree (consistency check).

**Agentic phase (M4, thesis-specific)**

- **FR-12** Extend the producer to simulate agentic scenarios: mark a configurable fraction of transactions as agent-initiated, populate the agentic envelope, and inject fraud patterns derived from the literature's attack classes (e.g., mandate replay → duplicate transactions; intent-scope violation → out-of-mandate amounts/categories; agent-compromise burst behavior modeled after tool-poisoning takeover).
- **FR-13** Evaluate whether the human-trained detector catches the injected agentic fraud patterns; analyze which SoK threat dimensions are/aren't detectable at the transaction layer. *(Details to be validated with the professor — this is the thesis's original contribution.)*

## 6. Non-Functional Requirements

- **NFR-1 Reproducibility:** entire stack from a clean clone: `docker compose up`; pinned versions; seeded randomness.
- **NFR-2 Throughput:** sustain ≥ 500 tx/s producer→stream-consumer on a developer laptop without unbounded consumer lag (demonstrates "volume/velocity" for the subject).
- **NFR-3 Latency:** stream-mode end-to-end (produce → score) p95 under 5 s with default micro-batch trigger.
- **NFR-4 Fault tolerance:** Spark checkpointing enabled; pipeline resumes after consumer restart without data loss (Kafka offsets + checkpoint).
- **NFR-5 No label leakage:** scoring paths compile without access to `is_fraud`; enforced by schema projection at the read boundary.
- **NFR-6 Documentation:** architecture diagram, runbook, and a mapping table *subject topic → where the project exercises it* (for the defense).

---

## 7. Milestones (scope-based, no fixed dates)

| # | Milestone | Definition of done |
|---|---|---|
| **M0** | Environment spike | Docker Compose with Kafka + Spark + HDFS + Hive all healthy; smoke test writes/reads each system |
| **M1** | **Checkpoint 1 — serving pipeline** | FR-1…FR-7 done; demo script; short design doc → **professor review** |
| **M2** | Batch training | FR-8, FR-9; model artifact + evaluation report (AUC-PR on Sparkov + ULB) |
| **M3** | Dual-mode detection | FR-10, FR-11; stream/batch consistency verified |
| **M4** | Agentic extension | FR-12, FR-13; agentic fraud-injection experiments + analysis chapter draft |
| **M5** | Stretch | Visualization (e.g., streaming dashboard of scores), Avro/Schema Registry migration, HBase serving store |

## 8. Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Hadoop/Hive Docker images are fragile & version-sensitive | M0 stalls | Time-boxed spike; fallback: Spark writes Parquet to HDFS and Hive is replaced by Spark SQL over external tables (documented trade-off) |
| 8 GB laptop can't run full stack | Demo pain | Tune JVM heaps; run speed and batch layers alternately, not concurrently; document minimum specs |
| Sparkov's fraud patterns are synthetic and easy | Inflated metrics | Report ULB benchmark alongside; be explicit about synthetic-data limitations in the thesis |
| Agentic injection (M4) has no ground truth to validate against | Weak contribution claim | Derive injection scenarios strictly from published attack classes (x402 five attacks, SoK vectors) and frame results as *detectability analysis*, not real-world performance |
| Professor redirects detection approach at consultation | Rework | M2/M3 sections marked provisional; pipeline (M1) is approach-agnostic by design |
| Streaming + model dependency mismatches (XGBoost in executors) | Integration bugs | Prefer Spark ML natively; if XGBoost, use `xgboost.spark` and pin versions early |

## 9. Open Questions (for the next professor consultation)

1. Is the **lambda architecture + Hive** framing the right depth of Hadoop-ecosystem coverage, or is e.g. an HBase serving layer expected too?
2. For detection: is a classical ensemble (XGBoost/RF) acceptable, or is a comparison with an unsupervised anomaly detector desired (relevant for label-free agentic fraud)?
3. Is the **M4 agentic fraud-injection** design (synthetic agentic metadata + attack patterns from the literature) acceptable as the thesis's original contribution, and how should it be evaluated?
4. Expected scale of the demo at defense: live streaming demo vs. recorded run + metrics?

## 10. References

- SoK: Security of Autonomous LLM Agents in Agentic Commerce — arXiv:2604.15367
- Five Attacks on the x402 Agentic Payment Protocol — arXiv:2605.11781
- MCP threat modeling (STRIDE/DREAD, 57 threats, tool poisoning) — arXiv:2603.22489
- Survey of agent communication protocols (MCP, A2A; 3-layer taxonomy) — arXiv:2506.19676
- AP2 announcement — cloud.google.com/blog/products/ai-machine-learning/announcing-agents-to-payments-ap2-protocol
- UCP under the hood — developers.googleblog.com/under-the-hood-universal-commerce-protocol-ucp/
- Systematic review: ML credit-card fraud detection under original class imbalance — MDPI Computers 14(10):437
- Sparkov dataset — kaggle.com/datasets/kartik2112/fraud-detection; generator — github.com/namebrandon/Sparkov_Data_Generation
- ULB credit-card dataset — kaggle.com/datasets/mlg-ulb/creditcardfraud
- SCARFF: Scalable streaming fraud detection with Spark (Kafka + Spark Streaming + Cassandra)
- Lambda-architecture baseline — github.com/udit-pandey/creditcardfrauddetection; Scala baseline — github.com/pixipanda/FraudDetection
