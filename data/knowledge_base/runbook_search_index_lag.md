# Search Index Staleness and Worker Stall

## Symptoms
Newly published items or updated records do not appear in site search results for more than 15 minutes.

## Root Cause
The asynchronous indexing consumer stalled on a malformed poison-pill document or lost connectivity to the search cluster, allowing the event queue to grow unbounded.

## Resolution Steps
1. Check consumer lag metrics and dead-letter queue counts for the search indexing topic.
2. Inspect worker logs for repeated deserialization errors on a specific document ID and route poison messages to the dead-letter queue.
3. Restart stalled indexing workers and trigger an incremental backfill for the missed time window.