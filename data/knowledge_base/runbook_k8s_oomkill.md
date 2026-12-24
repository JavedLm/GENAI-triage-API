# Kubernetes Pod CrashLoopBackOff and OOMKilled

## Symptoms
Service pods restart repeatedly in Kubernetes with status `CrashLoopBackOff` and last termination reason `OOMKilled` (Exit Code 137).

## Root Cause
Application memory consumption exceeded the pod container `resources.limits.memory` ceiling, often due to loading large files into memory or unbounded in-memory batch buffers.

## Resolution Steps
1. Run `kubectl describe pod <pod-name>` to confirm Exit Code 137 and inspect current memory limits.
2. Review memory usage metrics leading up to the crash to distinguish a sudden batch spike from a gradual memory leak.
3. Stream large payloads instead of buffering them in RAM, and adjust pod memory requests and limits appropriately.