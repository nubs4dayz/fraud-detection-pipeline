# PRD v2 — Context-Enriched Stream Scoring, Velocity Features & Explainability

| | |
|---|---|
| **Builds on** | [PRD.md](../PRD.md) (Checkpoint 1 + M2/M3 detection — all implemented) |
| **Trigger** | Professor consultation 2026-08-05: positive review of M0–M3; three additions required to conclude the subject |
| **Status** | Draft v1 — decisions locked after scoping discussion (see §3) |
| **Author** | Andrej Jankov |
| **Date** | 2026-08-05 |

---

## 1. Background — the professor's three requests

1. **Velocity feature (small).** The spec documents that per-card history
   features were deliberately excluded to keep stream/batch scoring
   bit-identical. The professor accepts the reasoning but wants the stream
   side to use the recent history that Kafka's retention window (7 days)
   makes available anyway — specifically the **sum of transaction amounts
   per card over a recent time range**, not just a count.
2. **SHAP explainability (small).** Compute SHAP values for the trained
   model(s) to show **which features contribute most** to fraud predictions.
3. **Customer-profile context for live scoring (larger).** Enrich **live
   stream scoring only** with per-customer context fetched from a mock
   endpoint / static JSON — e.g. the customer's favourite/most common
   shopping places — used *together with* the model's features. Motivating
   example: customer↔merchant distance is **misleading for online
   purchases**; profile context should correct for that. Explicit mandate:
   *implement it and observe how it behaves.*

## 2. Goals & non-goals

### Goals

- **G5 — Velocity signal:** a trailing-window `sum(amt)` per card as a model
  feature, computed consistently at training time and in the live stream.
- **G6 — Explainability:** SHAP values for both models, surfaced in the demo
  console; the v2 SHAP chart must show whether the new context features
  actually carry signal (the professor's "see how it behaves").
- **G7 — Context-enriched live scoring:** a derived customer-profile store,
  a mock profile endpoint, and an enriched stream-scoring mode whose model
  uses profile features; measurable v1-vs-v2 comparison on the held-out
  test period.
- **G8 — Preserve everything already proven:** the existing stateless model,
  batch mode, and the bit-identical FR-11 consistency demo remain untouched.

### Non-goals

- Replacing the v1 model or weakening the FR-11 guarantee (v2 is additive).
- A real user-profile service (auth, persistence, CRUD) — the store is
  derived offline; the endpoint is a read-only mock by design.
- Batch scoring with the v2 model (professor scoped context to live stream;
  v2 batch evaluation happens once, offline, at training time).
- Per-event HTTP enrichment inside Spark (see §3.3 — rejected as the known
  stream-enrichment anti-pattern; the mock endpoint serves inspection).

## 3. Design decisions (locked 2026-08-05)

### 3.1 Two models, not one

| | **v1 (existing, untouched)** | **v2 (new)** |
|---|---|---|
| Features | 7 stateless per-event | v1 + velocity + profile features |
| Used by | plain stream, scoring stream, batch scoring | **enriched stream mode only** |
| Consistency claim | bit-identical stream↔batch (FR-11) | n/a — stream-only by scope |
| Artifacts | `/models/gbt` | `/models/gbt_v2` |

Rationale: a GBT can only use features it was trained on, so context
requires retraining; scoping v2 to the stream matches the professor's
framing *and* keeps the thesis's strongest demonstration (structural
consistency) intact. Side benefit: v1 vs v2 becomes a controlled
experiment — same split, same algorithm, features are the only variable.

### 3.2 Velocity = trailing 24 h `sum(amt)` per card, one definition, two executions

- **Definition (single source of truth):** for a transaction at time *t* on
  card *c*: `amt_24h = Σ amt of c's transactions in [t − 24 h, t)` —
  strictly *before* t, excluding the current transaction (no self-leak).
- **Training/evaluation:** computed over the 2019–2020 warehouse with a
  time-range window function (`SUM(amt) OVER (PARTITION BY cc_num_hash
  ORDER BY unix_ts RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING)`) —
  point-in-time correct by construction.
- **Live stream:** each 5 s micro-batch joins its events against the **raw
  parquet store the stream itself writes** (partition-pruned to today +
  yesterday), aggregating the same definition. No exotic stateful-streaming
  APIs; the store the batch layer already trusts is the state.
- Window choice: 24 h (velocity fraud is an hours-scale signal) — well
  inside the 7-day retention the professor referenced. The window is a
  constructor parameter, so 7 d variants are a config change, not code.

### 3.3 Profiles: derived from data, served two ways

- **ProfileBuilder (Spark batch job)** derives one profile per
  `cc_num_hash` from **train-period data only** (2019-01 → 2020-06-21 — a
  profile that peeked at test-period behaviour would leak):
  top-3 categories with shares, known-merchant set (bounded), home location
  (median lat/long), amount mean/std, **online share** (fraction of
  `*_net` category purchases), transaction count.
  Output: parquet + JSON at `/data/profiles/` in HDFS.
- **Stream consumption: broadcast join.** The enriched job loads profiles
  once at startup as a broadcast DataFrame — the idiomatic
  slowly-changing-dimension enrichment. ~1,000 customers ≈ trivially
  broadcastable; the pattern is the same at 10 M profiles (broadcast becomes
  a regular join).
- **Mock endpoint: `GET /profile/{cc_num_hash}`** served by the demo console
  from the same JSON the stream loads — satisfying the "endpoint / static
  JSON" framing honestly: one profile store, two access paths (bulk for the
  stream, per-key for humans/demo). A UI *profile inspector* panel fetches
  and renders it.
- Unknown cards (no profile): neutral defaults + `profile_missing = 1` as an
  explicit model feature — absence of history is itself signal.

### 3.4 The professor's distance point, as features

`geo_km` stays, joined by:

| Feature | Definition | Why |
|---|---|---|
| `is_online` | category ends in `_net` | Sparkov encodes channel in category |
| `geo_km_physical` | `geo_km × (1 − is_online)` | distance zeroed for online purchases — the professor's exact correction |
| `home_km` | haversine(profile home, merchant) | anomaly vs *habitual* location, not tx GPS |
| `category_affinity` | share of card's train-period tx in this category | "favourite shopping places" |
| `merchant_known` | merchant ∈ profile's known set | first-time-merchant signal |
| `amt_zscore` | (amt − profile mean) ÷ profile std | personal amount anomaly |
| `online_affinity_gap` | `is_online − profile online share` | online purchase from an offline-habits customer |
| `amt_24h` (log1p) | §3.2 velocity | burst spending |
| `profile_missing` | no profile found | absence-of-history signal |

### 3.5 SHAP: TreeExplainer on the real model

`shap.TreeExplainer` supports PySpark `GBTClassificationModel` directly
(driver-side, pandas rows, `check_additivity=False`) — exact tree-path
attribution on the deployed model, no surrogate. A batch job samples ~2,000
test-period rows, computes SHAP for **both v1 and v2**, persists global
mean-|SHAP| per feature (+ per-feature direction summary) as JSON to HDFS;
the console renders bar charts. Requires `shap`/`pandas`/`numba` added to
the custom Spark image.

## 4. Architecture

```mermaid
flowchart TB
    subgraph OFFLINE["🗄️ Batch layer (offline, once per model version)"]
        WH[(💾 Hive warehouse<br/>2019–20 history)]
        PB[⚙️ ProfileBuilder<br/>train-period only]
        VT[⚙️ v2 Training<br/>velocity via window fns<br/>+ profile join]
        SH[📊 SHAP job<br/>TreeExplainer v1 & v2]
        WH --> PB --> PS[(📦 /data/profiles)]
        WH --> VT
        PS --> VT
        VT --> M2[(🧠 /models/gbt_v2)]
        M2 --> SH
        M1[(🧠 /models/gbt v1)] --> SH
        SH --> SJ[(📈 shap_meta JSON)]
    end

    subgraph LIVE["⚡ Enriched stream mode (live)"]
        K[📨 Kafka transactions] --> ES[🔄 EnrichedScoringStreamJob]
        RAW[(💾 raw parquet<br/>today + yesterday)] -->|24h velocity join| ES
        PS -->|broadcast join| ES
        M2 --> ES
        ES --> FSE[📬 fraud-scores-enriched]
        ES --> RAW
    end

    subgraph UI["🖥️ Demo console additions"]
        FSE --> FEED[live enriched feed]
        SJ --> SHAPP[SHAP panel v1 vs v2]
        PS --> PEP[🔌 GET /profile/hash<br/>+ profile inspector]
        EVAL[v1 vs v2 evaluation table]
    end

    classDef store fill:#E6E6FA,stroke:#333,stroke-width:2px,color:darkblue
    classDef job fill:#90EE90,stroke:#333,stroke-width:2px,color:darkgreen
    classDef live fill:#87CEEB,stroke:#333,stroke-width:2px,color:darkblue
    class WH,PS,M1,M2,SJ,RAW store
    class PB,VT,SH job
    class K,ES,FSE,FEED,SHAPP,PEP,EVAL live
```

The enriched stream job **subclasses** the existing scoring job (as that
subclasses the base stream job) — the raw/DLQ/volume sinks are inherited;
only the scoring sink changes (enrich → v2 model → new topic).

## 5. Functional requirements

**F1 — Velocity (professor request 1)**

- **FR-14** A `VelocityFeature` component computes trailing-24 h
  `sum(amt)` per card, strictly excluding the current transaction, with one
  definition reused by training (window functions over the warehouse) and
  by the stream (micro-batch join against the pruned raw store).
- **FR-15** The enriched stream tolerates raw-store gaps (empty partitions
  → velocity 0, never a crash) and its scoring latency stays within the
  existing 5 s p95 budget despite the per-micro-batch join.

**F2 — Explainability (professor request 2)**

- **FR-16** A SHAP job computes TreeExplainer values for **both** models on
  a seeded ~2,000-row test-period sample; outputs per-feature global
  mean |SHAP| + sign summary to `/models/shap_meta` (JSON).
- **FR-17** The console renders SHAP as horizontal bar charts, v1 and v2
  side by side; the v2 chart must make visible whether velocity/profile
  features rank above, between, or below the original seven.

**F3 — Context-enriched live scoring (professor request 3)**

- **FR-18** `ProfileBuilder` derives per-card profiles from train-period
  warehouse data only (§3.3 contents); writes parquet + JSON to HDFS;
  re-runnable (overwrite semantics); ships a documented schema.
- **FR-19** The demo console serves `GET /profile/{cc_num_hash}` (mock
  profile service) from the built profile store, plus a *profile inspector*
  panel (enter/pick a card hash → rendered profile + raw JSON + the curl
  command, consistent with the console's command-transparency principle).
- **FR-20** `EnrichedFeatureEngineer` extends the v1 features with §3.4's
  nine context features; NFR-5 still holds (no `is_fraud` on any scoring
  path); unknown cards get defaults + `profile_missing=1`.
- **FR-21** A v2 training job reuses the existing TimeSplitter /
  ClassWeighter / threshold-selection machinery unchanged; artifacts to
  `/models/gbt_v2`; its report includes **both** models' test metrics so
  the uplift (or absence — a legitimate finding) is one table.
- **FR-22** `EnrichedScoringStreamJob` (subclass of the scoring job):
  broadcast-joins profiles, computes velocity per micro-batch, scores with
  v2, emits `{event_id, score, is_fraud_pred, latency_ms}` to
  **`fraud-scores-enriched`** (new topic, kafka-init); registered in the
  UI's speed-layer exclusion group.
- **FR-23** Console additions: an *Enriched scoring* stream card (build
  profiles → train v2 → run, with in-card errors when prerequisites are
  missing), a live feed for the new topic, and the v1-vs-v2 evaluation
  table (FR-21's report).
- **FR-24** FR-11 regression guard: the existing v1 batch-vs-stream
  consistency check still passes bit-identically after all v2 additions
  (asserted in the final E2E pass).

## 6. Non-functional requirements

- **NFR-7 No leakage, extended:** profiles from train-period data only;
  velocity windows end strictly before the event; v2 threshold selected on
  validation, never test. The v1/v2 comparison uses the identical split.
- **NFR-8 Graceful degradation:** missing profile store or raw-store
  partitions must degrade (defaults / zero velocity + a logged warning),
  never crash the stream.
- **NFR-9 Engineering gates unchanged:** TDD for every new class,
  `mypy --strict` zero errors, jobs runnable via documented `make` targets
  that the UI wraps (command transparency preserved).

## 7. Milestones

| # | Milestone | Definition of done |
|---|---|---|
| **M6** | Foundations | ProfileBuilder + profile store; VelocityFeature with proven training≡stream definition (unit-tested on identical fixtures); `fraud-scores-enriched` topic; mock endpoint + inspector panel |
| **M7** | Models & explainability | EnrichedFeatureEngineer; v2 trained + v1-vs-v2 report; SHAP job + JSON artifacts; Spark image rebuilt with shap/pandas |
| **M8** | Live mode & conclusion | EnrichedScoringStreamJob live on real replay; console panels (enriched feed, SHAP charts, v1-vs-v2 table); FR-24 regression pass; docs updated (SPECIFICATION §12, demo runbook) |

## 8. Risks & mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| **Replay time-compression inflates velocity.** Replaying months of a card's history at 300 tx/s stuffs its 24 h window with what was originally weeks of spending → v2 scores skew high during demos. | Demo scores unrepresentative; could look "broken" on stage | Expected, documented, and *narratable*: "watch the velocity feature react as we compress a month into a minute." Offline v1-vs-v2 evaluation (FR-21) is the honest metric; the demo narration explains the artifact up front |
| Per-micro-batch raw-store join adds latency | p95 > 5 s budget | Join is pruned to ≤2 date partitions and aggregates one key; measure in M8; fallback = lengthen trigger to 10 s (documented trade-off) |
| shap/numba install on arm64 Python 3.10 image | M7 blocked | Verified wheels exist for the image's platform; pin versions; fallback = run SHAP locally against an exported sample parquet |
| TreeExplainer/PySpark edge cases (`check_additivity`, margin outputs) | SHAP values wrong or job fails | Known flags documented; sanity check: sum(SHAP) ≈ margin on a handful of rows; fallback = KernelExplainer on a smaller sample |
| Profile join drops stream throughput | Enriched mode lags | Broadcast of ~1k rows is negligible; assert sustained ≥300 tx/s in M8 |
| v2 shows no uplift over v1 | "Was it worth it?" at the defense | A legitimate experimental finding — synthetic Sparkov fraud may not exercise profile signals; SHAP (FR-17) shows *whether* and *which* context features carry weight either way |

## 9. Open questions (next consultation)

1. Is offline v2 evaluation (FR-21) sufficient, or does the professor want
   a live A/B-style comparison (same replay scored by both stream modes
   side by side)? The two-topic design already permits it.
2. Should the profile store eventually feed the **agentic** phase (M4) —
   e.g. agent-initiated transactions violating the *human's* profile as an
   injected fraud pattern? (Natural continuation; out of scope here.)
