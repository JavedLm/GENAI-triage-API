# Redis Memory Pressure and Cache Stampede

## Symptoms
Redis hit ratio drops sharply, eviction counters spike, and backend database CPU surges simultaneously.

## Root Cause
Unbounded cache keys without TTL expiration fill Redis `maxmemory`, causing `allkeys-lru` to evict hot session and catalog keys and triggering simultaneous database fallback queries.

## Resolution Steps
1. Run `INFO memory` and `redis-cli --bigkeys` to locate oversized keys or prefixes missing TTLs.
2. Add jittered TTLs to newly written cache entries so hot keys do not expire at the exact same second.
3. Temporarily increase Redis memory allocation or enable request coalescing on hot endpoints.