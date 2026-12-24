# Billing Payment Webhook Delivery Failures

## Symptoms
Customers report paid invoices still showing as unpaid or subscriptions failing to activate after checkout. Payment provider dashboard shows failing webhook deliveries with 500 or timeout errors.

## Root Cause
The webhook endpoint performs heavy synchronous work before returning HTTP 200, causing provider timeouts, or signature verification fails after a rotated webhook signing secret.

## Resolution Steps
1. Check the payment provider webhook logs for HTTP status codes and timeout errors.
2. Confirm the `BILLING_WEBHOOK_SECRET` matches the active endpoint secret in the provider dashboard.
3. Replay failed webhook events from the provider dashboard after confirming the handler enforces idempotency keys.