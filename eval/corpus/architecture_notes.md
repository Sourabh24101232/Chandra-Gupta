# NovaPay Ledger Service — Internal Architecture Notes

## Overview & Reliability Targets
The NovaPay Ledger Service processes real-time merchant payouts and settlement entries. Its reliability targets are a p99 write latency under `180ms` for single-transfer requests and `99.95%` monthly uptime.

All mutating HTTP requests must supply an `X-Idemp-Key` header. Deduplication records are cached in Redis with a `48`-hour TTL so accidental client retries never produce duplicate ledger entries.

## Retry Policy & Circuit Breaker
Transient downstream failures follow exponential backoff with full jitter: a `200ms` base delay, a `12s` maximum delay, and at most `4` retry attempts per operation.

A per-partner circuit breaker opens after `5` consecutive `502` or `503` responses inside a `30`-second rolling window. Once open, requests fail fast for `45` seconds (`CB_HALF_OPEN_SEC=45`) before issuing a single half-open probe.

## Storage, Partitioning & Archival
Primary transaction state lives in PostgreSQL 16 using declarative range partitioning on the `settlement_month` column. Automated jobs pre-create partitions covering `[now-2, now+3]` months to avoid write errors during month rollovers.

Rows older than `18` months (`ARCHIVE_RETENTION_MONTHS=18`) are exported nightly to S3 Glacier Deep Archive in Parquet format and dropped from hot partitions after checksum verification.

## Batch Reconciliation & Event Streaming
Scheduled batch reconciliation executes daily at `02:15 UTC` via Temporal workflows that compare internal journal totals against bank settlement files.

Completed settlement events are published to the Kafka topic `orders.settled.v2`. Distributed traces are exported using OpenTelemetry collectors to the internal observability cluster.

## Security & Webhooks
External API callers authenticate with short-lived RS256 JWTs (`15`-minute TTL). Signing keys carry a `kid` header and rotate automatically every `30` days. Internal service-to-service traffic is encrypted with mTLS.

Outbound merchant webhooks are signed using `WEBHOOK_SIGNING_ALGO=HMAC-SHA256`, and strict ISO-4217 currency checks are enforced when `LEDGER_STRICT_CURRENCY=true`.
