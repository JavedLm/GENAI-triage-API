# Transactional Email Delivery Delays and Bounces

## Symptoms
Users do not receive password reset or verification emails, and the mail provider reports rising soft bounces or spam rejections.

## Root Cause
Misconfigured DNS authentication records (SPF, DKIM, or DMARC) after a domain update, or an SMTP worker queue backlog caused by upstream throttling.

## Resolution Steps
1. Verify SPF, DKIM, and DMARC TXT records for the sending domain using a DNS lookup tool.
2. Check the transactional email queue depth and worker retry logs for provider rate-limit responses.
3. Separate high-priority password reset mail onto a dedicated queue ahead of bulk notification digests.