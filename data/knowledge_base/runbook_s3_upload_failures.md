# Object Storage Presigned URL and CORS Upload Failures

## Symptoms
Frontend file uploads fail directly in the browser with HTTP 403 SignatureDoesNotMatch, AccessDenied, or CORS preflight errors.

## Root Cause
Presigned upload URLs expired before large uploads began, client headers like `Content-Type` did not match the signed request, or the bucket CORS policy omitted the frontend origin.

## Resolution Steps
1. Inspect the browser network tab to distinguish a 403 signature mismatch from a missing `Access-Control-Allow-Origin` header.
2. Verify the backend presigned URL expiration TTL and confirm the client sends the exact signed `Content-Type` header.
3. Update the object storage bucket CORS rules to explicitly allow the frontend domain and `PUT` method.