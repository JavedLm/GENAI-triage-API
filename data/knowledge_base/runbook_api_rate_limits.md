# API Gateway HTTP 429 Rate Limit Spikes

## Symptoms
Enterprise clients or mobile apps report bursts of HTTP 429 Too Many Requests responses accompanied by `Retry-After` headers.

## Root Cause
A misconfigured client retry loop without exponential backoff, or a single tenant sharing a default IP-based rate limit bucket behind a corporate NAT gateway, triggers token bucket exhaustion.

## Resolution Steps
1. Check gateway access logs grouped by tenant API key and source IP address.
2. Identify whether traffic is legitimate burst demand or a tight retry loop from a specific SDK version.
3. Switch affected enterprise tenants from IP-based limits to per-API-key quotas and advise clients to honor the `Retry-After` header.