# Auth Service JWT Validation Failures

## Symptoms
Users receive sudden spikes of HTTP 401 Unauthorized errors across API endpoints immediately following an authentication service deployment or key rotation.

## Root Cause
The API gateway caches the JSON Web Key Set (JWKS) public keys. When the auth service rotates its signing key ID (`kid`), requests signed with the new key fail validation until the gateway refreshes its cache.

## Resolution Steps
1. Verify the active signing key ID (`kid`) in the auth service environment configuration.
2. Check the JWKS cache TTL on the API gateway and trigger a manual JWKS cache flush if stale.
3. Confirm both old and new public keys remain published in the `/.well-known/jwks.json` endpoint during the 24-hour rotation overlap window.