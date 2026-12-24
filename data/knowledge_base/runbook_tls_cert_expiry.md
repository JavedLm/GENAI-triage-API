# TLS Certificate Expiration and Handshake Errors

## Symptoms
Browsers and API clients fail to connect with `ERR_CERT_DATE_INVALID`, `SSLHandshakeException`, or `certificate has expired` errors.

## Root Cause
Automated ACME certificate renewal via cert-manager failed silently because a DNS-01 or HTTP-01 challenge record was blocked or misconfigured.

## Resolution Steps
1. Inspect the active certificate expiration date using `openssl s_client -connect <host>:443`.
2. Check cert-manager certificate and challenge events for DNS permission or firewall errors.
3. Fix the validation record, force an immediate certificate re-issuance, and verify the ingress controller reloads the new secret.