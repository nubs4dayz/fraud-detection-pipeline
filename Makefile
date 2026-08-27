# Transaction fraud-detection pipeline — Checkpoint 1 (M0–M1)
# One-command workflow: `make up` then `make demo` (FR-7).

COMPOSE       = docker compose
EXECUTOR_MEM ?= 1g
SPARK_SUBMIT  = $(COMPOSE) exec -T -e PYTHONPATH=/workspace/src spark-master \
                /opt/spark/bin/spark-submit \
                --master spark://spark-master:7077 \
                --conf spark.executorEnv.PYTHONPATH=/workspace/src \
                --conf spark.sql.shuffle.partitions=4 \
                --executor-memory $(EXECUTOR_MEM)
KAFKA_PACKAGE = org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.8
START        ?= 2020-01-01
END          ?= 2099-12-31
RATE         ?= 50
MODEL_PATH   ?= hdfs://namenode:8020/models/gbt
MAX_ITER     ?= 50

.PHONY: help up down clean-volumes smoke test test-integration test-all \
        sample-data produce stream init-warehouse batch-summary hive-queries demo

help: ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "%-18s %s\n", $$1, $$2}'

up: ## start the full stack (Kafka, HDFS, Hive, Spark)
	$(COMPOSE) up -d --wait || $(COMPOSE) up -d
	@echo "UIs: HDFS http://localhost:9870  Spark http://localhost:8180  HS2 http://localhost:10002"

down: ## stop the stack (data volumes survive)
	$(COMPOSE) down

clean-volumes: ## stop the stack AND delete all data volumes
	$(COMPOSE) down -v

smoke: ## M0 smoke test: write+read each system
	./scripts/smoke.sh

test: ## fast unit tests (TDD suite)
	uv run pytest tests/unit -q

typecheck: ## strict static typing gate (must be zero errors)
	uv run mypy . --strict

ui: ## demo console (FastAPI+Jinja+htmx) on http://localhost:8500
	uv run fraudpipe-ui

ui-stop: ## stop the demo console (whether foreground-orphaned or backgrounded)
	-pkill -f fraudpipe-ui

test-integration: ## testcontainers Kafka round-trip (needs Docker)
	uv run pytest tests/integration -m integration -q

test-all: test test-integration ## everything that runs without the compose stack

sample-data: ## deterministic Sparkov-shaped sample CSV (no Kaggle needed)
	uv run python -c "from pathlib import Path; \
	  from fraudpipe.producer.sample_data import SampleDataGenerator; \
	  Path('data/sample').mkdir(parents=True, exist_ok=True); \
	  SampleDataGenerator(seed=42).write_csv(Path('data/sample/sample.csv'), rows=5000); \
	  print('data/sample/sample.csv written')"

produce: ## replay transactions to Kafka (FR-1/FR-2); RATE=n, CSV=path override
	uv run fraudpipe-producer --rate $(RATE) $(if $(CSV),--csv $(CSV),) $(ARGS)

stream: ## run the speed layer (FR-3/FR-4) in the Spark cluster (blocks)
	$(SPARK_SUBMIT) --packages $(KAFKA_PACKAGE) --conf spark.cores.max=2 \
	  /workspace/src/fraudpipe/streaming/job.py

init-warehouse: ## create Hive external table + partition discovery + views (FR-5)
	uv run python -m fraudpipe.warehouse.ddl | \
	  $(COMPOSE) exec -T hiveserver2 beeline -u jdbc:hive2://localhost:10000 -f /dev/stdin

batch-summary: ## batch stats over a Hive date range (FR-6); START/END=YYYY-MM-DD
	$(SPARK_SUBMIT) --conf spark.cores.max=2 --conf spark.ui.enabled=false \
	  /workspace/src/fraudpipe/batch/summary.py --start $(START) --end $(END)

hive-queries: ## documented horizontal/vertical partitioning queries (FR-5)
	$(COMPOSE) exec -T hiveserver2 beeline -u jdbc:hive2://localhost:10000 \
	  --silent=true -f /dev/stdin < scripts/partitioning_queries.sql

demo: ## end-to-end demo (FR-7): produce → stream → warehouse → batch
	./scripts/demo.sh

# ── M2/M3: detection ─────────────────────────────────────────────────────────

backfill: ## bulk-load Sparkov CSVs into Hive with ORIGINAL 2019–2020 dates (FR-8 prereq)
	$(SPARK_SUBMIT) --conf spark.cores.max=4 /workspace/src/fraudpipe/batch/backfill.py \
	  --csv /workspace/data/raw/sparkov/fraudTrain.csv /workspace/data/raw/sparkov/fraudTest.csv

train: ## train GBT on Hive (time split, class weights) + FR-9 metrics; MAX_ITER=n
	$(MAKE) EXECUTOR_MEM=3g _train

_train:
	$(SPARK_SUBMIT) --conf spark.cores.max=4 /workspace/src/fraudpipe/ml/train.py \
	  --model-path $(MODEL_PATH) --max-iter $(MAX_ITER)

stream-score: ## speed layer WITH live model scoring → fraud-scores topic (FR-10)
	$(SPARK_SUBMIT) --packages $(KAFKA_PACKAGE) --conf spark.cores.max=2 \
	  /workspace/src/fraudpipe/streaming/scoring_job.py --model-path $(MODEL_PATH)

# ── PRD v2: context-enriched mode ────────────────────────────────────────────

build-profiles: ## derive per-card profiles from train-period history (PRD v2)
	$(SPARK_SUBMIT) --conf spark.cores.max=4 /workspace/src/fraudpipe/ml/profiles.py

train-v2: ## train the context-enriched model + v1-vs-v2 report (PRD v2)
	$(MAKE) EXECUTOR_MEM=4g _train-v2

_train-v2:
	$(SPARK_SUBMIT) --conf spark.cores.max=4 --driver-memory 2g \
	  --conf spark.sql.shuffle.partitions=32 \
	  /workspace/src/fraudpipe/ml/train_v2.py --max-iter $(MAX_ITER)

shap: ## SHAP explainability for both models → /models/shap_meta (PRD v2)
	$(MAKE) EXECUTOR_MEM=2g _shap

_shap:
	$(SPARK_SUBMIT) --conf spark.cores.max=4 --driver-memory 2g /workspace/src/fraudpipe/ml/shap_job.py

stream-score-v2: ## enriched live scoring → fraud-scores-enriched topic (PRD v2)
	$(SPARK_SUBMIT) --packages $(KAFKA_PACKAGE) --conf spark.cores.max=2 \
	  /workspace/src/fraudpipe/streaming/enriched_scoring_job.py

batch-score: ## score a Hive dt range with the same model (FR-11); START/END, COMPARE=1
	$(SPARK_SUBMIT) --packages $(KAFKA_PACKAGE) --conf spark.cores.max=2 \
	  /workspace/src/fraudpipe/batch/score.py --model-path $(MODEL_PATH) \
	  --start $(START) --end $(END) $(if $(COMPARE),--compare-with-stream,)
