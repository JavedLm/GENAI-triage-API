# Canary Deployment Regression and Rollback

## Symptoms
Error rates jump above 2 percent on the canary deployment group within 10 minutes of a production release while the stable baseline remains healthy.

## Root Cause
A backwards-incompatible schema change, missing environment variable, or broken dependency introduced in the newly deployed container image.

## Resolution Steps
1. Halt progressive traffic shifting immediately and route 100 percent of traffic back to the previous stable revision.
2. Compare container logs and environment variables between the failed canary and the stable release.
3. Tag the broken release artifact as blocked in the container registry before opening a post-incident fix PR.