-- FR-5: queries demonstrating horizontal and vertical partitioning.

-- ── Horizontal partitioning (by date) ───────────────────────────────────────
-- Partitions are directories in HDFS: /data/raw/transactions/dt=YYYY-MM-DD
SHOW PARTITIONS fraud.transactions_raw;

-- Partition pruning: this scans ONLY the matching dt directories, not the table
SELECT dt, COUNT(*) AS tx_count, ROUND(SUM(amt), 2) AS volume
FROM fraud.transactions_raw
WHERE dt >= date_sub(current_date, 7)
GROUP BY dt
ORDER BY dt;

-- Per-category volumes inside one partition
SELECT category, COUNT(*) AS tx_count, ROUND(AVG(amt), 2) AS avg_amount
FROM fraud.transactions_raw
WHERE dt = current_date
GROUP BY category
ORDER BY tx_count DESC;

-- ── Vertical partitioning (feature vs label columns) ────────────────────────
-- Scoring/analytics read the feature view: the label column does not exist here
DESCRIBE fraud.v_transaction_features;

SELECT category, ROUND(AVG(amt), 2) AS avg_amount
FROM fraud.v_transaction_features
GROUP BY category
ORDER BY avg_amount DESC
LIMIT 5;

-- Training/evaluation joins labels back on the event key
SELECT f.category,
       COUNT(*)                     AS tx_count,
       SUM(l.is_fraud)              AS fraud_count,
       ROUND(AVG(l.is_fraud), 4)    AS fraud_rate
FROM fraud.v_transaction_features f
JOIN fraud.v_transaction_labels  l ON f.event_id = l.event_id
GROUP BY f.category
ORDER BY fraud_rate DESC;
