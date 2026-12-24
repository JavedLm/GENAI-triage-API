# Database High Read Latency and Replication Lag

## Symptoms
Dashboard endpoints exceed p95 latency of 3 seconds and read replicas report stale data lagging more than 30 seconds behind the primary database.

## Root Cause
Unindexed sequential scans on large tables saturate disk I/O on the primary instance, delaying WAL replay on read replicas.

## Resolution Steps
1. Query `pg_stat_statements` to identify the top queries by total execution time.
2. Run `EXPLAIN ANALYZE` on slow queries to spot missing composite indexes.
3. Route non-critical analytics traffic away from the primary and create missing indexes using `CREATE INDEX CONCURRENTLY`.