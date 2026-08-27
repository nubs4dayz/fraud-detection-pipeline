#!/usr/bin/env bash
# M0 smoke test: write to and read from every system in the stack.
set -uo pipefail

PASS=0
FAIL=0

check() {
  local name="$1"; shift
  if "$@" >/dev/null 2>&1; then
    echo "PASS  $name"
    PASS=$((PASS + 1))
  else
    echo "FAIL  $name"
    FAIL=$((FAIL + 1))
  fi
}

echo "── Kafka ──"
check "kafka: topics exist" bash -c "
  docker compose exec -T kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:19092 --list | grep -q '^transactions$'"
# round-trip goes through a dedicated scratch topic: the real `transactions`
# topic is not fresh (checking its FIRST message is order-fragile) and must
# not be polluted with non-envelope payloads that would land in the DLQ
check "kafka: produce+consume round-trip" bash -c "
  docker compose exec -T kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:19092 --create --if-not-exists --topic smoke-test --partitions 1 --replication-factor 1 >/dev/null &&
  echo 'smoke-\$(date +%s)' | docker compose exec -T kafka /opt/kafka/bin/kafka-console-producer.sh --bootstrap-server localhost:19092 --topic smoke-test &&
  docker compose exec -T kafka /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server localhost:19092 --topic smoke-test --from-beginning --max-messages 1 --timeout-ms 15000 | grep -q smoke"

echo "── HDFS ──"
check "hdfs: write file" bash -c "
  docker compose exec -T namenode bash -c 'echo smoke | hdfs dfs -put -f - /smoke.txt'"
check "hdfs: read file back" bash -c "
  docker compose exec -T namenode hdfs dfs -cat /smoke.txt | grep -q smoke"

echo "── Hive ──"
check "hive: create+query table via beeline" bash -c "
  docker compose exec -T hiveserver2 beeline -u jdbc:hive2://localhost:10000 \
    -e 'CREATE TABLE IF NOT EXISTS smoke_test (id INT); INSERT OVERWRITE TABLE smoke_test VALUES (42); SELECT * FROM smoke_test;' 2>/dev/null | grep -q 42"

echo "── Spark ──"
check "spark: submit job against cluster" bash -c "
  docker compose exec -T spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    --conf spark.ui.enabled=false \
    /workspace/scripts/spark_smoke.py"
check "spark: read/write HDFS parquet" bash -c "
  docker compose exec -T spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    --conf spark.ui.enabled=false \
    --conf spark.hadoop.fs.defaultFS=hdfs://namenode:8020 \
    /workspace/scripts/spark_smoke.py --hdfs"

echo
echo "smoke: $PASS passed, $FAIL failed"
exit $((FAIL > 0))
