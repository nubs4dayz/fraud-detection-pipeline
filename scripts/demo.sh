#!/usr/bin/env bash
# FR-7: end-to-end demo. Requires `make up` to have completed.
#
# Flow: (sample or real) CSV → producer → Kafka → Spark streaming
#       → HDFS parquet (dt partitions) + DLQ → Hive tables → Spark batch summary.
set -euo pipefail
cd "$(dirname "$0")/.."

DEMO_TX=${DEMO_TX:-2000}
RATE=${RATE:-200}

echo "── 1/6 data ────────────────────────────────────────────────"
if [ -f data/raw/sparkov/fraudTrain.csv ]; then
  CSV="data/raw/sparkov/fraudTrain.csv"
  echo "using real Sparkov dataset"
else
  make -s sample-data
  CSV="data/sample/sample.csv"
  echo "Kaggle data not found — using seeded sample data ($CSV)"
fi

echo "── 2/6 start speed layer (background) ──────────────────────"
LOG=$(mktemp -t fraudpipe-stream)
make -s stream > "$LOG" 2>&1 &
STREAM_PID=$!
# killing the host-side exec client does NOT stop the driver inside the
# container — terminate it explicitly
trap 'kill $STREAM_PID 2>/dev/null || true; \
      docker compose exec -T spark-master pkill -f streaming/job.py 2>/dev/null || true' EXIT
echo "streaming job starting (log: $LOG)"

echo "── 3/6 replay $DEMO_TX transactions at $RATE tx/s (FR-1/FR-2) ─"
uv run fraudpipe-producer --csv "$CSV" --rate "$RATE" --limit "$DEMO_TX" --malform-every 250

echo "── 4/6 wait for parquet to grow in HDFS (FR-4) ─────────────"
bytes_before=$(docker compose exec -T namenode hdfs dfs -count /data/raw/transactions 2>/dev/null | awk '{print $3}' || echo 0)
for _ in $(seq 1 36); do
  bytes_now=$(docker compose exec -T namenode hdfs dfs -count /data/raw/transactions 2>/dev/null | awk '{print $3}' || echo 0)
  if [ "$bytes_now" -gt "${bytes_before:-0}" ]; then
    echo "raw store grew: ${bytes_before:-0} → $bytes_now bytes"
    docker compose exec -T namenode hdfs dfs -ls /data/raw/transactions | grep dt= || true
    break
  fi
  sleep 5
done

echo "── 5/6 dead-letter topic sample (FR-3) ─────────────────────"
docker compose exec -T kafka /opt/kafka/bin/kafka-console-consumer.sh \
  --bootstrap-server localhost:19092 --topic transactions-dlq \
  --from-beginning --max-messages 2 --timeout-ms 20000 2>/dev/null | cut -c1-80 || true

echo "── 6/6 warehouse + batch layer (FR-5/FR-6) ─────────────────"
make -s init-warehouse >/dev/null
make -s batch-summary START=2020-01-01 END=2099-12-31 | sed -n '/=== BATCH SUMMARY ===/,$p'

echo
echo "demo complete — streaming job left running? no (stopped on exit)."
echo "UIs: HDFS http://localhost:9870 | Spark http://localhost:8180"
