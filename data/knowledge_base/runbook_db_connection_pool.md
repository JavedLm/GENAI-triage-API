# PostgreSQL Connection Pool Exhaustion

## Symptoms
API endpoints return HTTP 500 or 503 errors with `QueuePool limit of size overflow reached` or `connection timeout expired` in application logs.

## Root Cause
Long-running transactions or leaked database sessions exhaust all available worker connections in PgBouncer or SQLAlchemy, blocking new requests from acquiring a connection.

## Resolution Steps
1. Inspect active connections using `pg_stat_activity` and look for queries stuck in `idle in transaction`.
2. Terminate runaway sessions older than 5 minutes using `pg_terminate_backend(pid)`.
3. Verify application pool sizes against the PostgreSQL `max_connections` ceiling and check for recent code changes missing context managers.