# NovaPay Ledger Service — API Error Codes & Runtime Flags

| Code | HTTP Status | Description & Resolution |
| :--- | :---: | :--- |
| `NP-4019` | `401` | Expired or revoked `kid` header during RS256 JWT verification. Refresh client tokens or sync the rotated JWKS endpoint. |
| `NP-4082` | `409` | Idempotency key conflict: the same `X-Idemp-Key` was reused with a different SHA-256 request body hash. Generate a new key per distinct payload. |
| `NP-4291` | `429` | Tenant burst quota exceeded. Standard tier limit is `1,200` requests/min; Enterprise tier limit is `4,500` requests/min. |
| `NP-5037` | `503` | Downstream clearing house unreachable. Automatic retry is bypassed if `RECON_SKIP_FALLBACK=true`. |
| `NP-5094` | `500` | Partition routing failure when `settlement_month` falls outside the pre-created `[now-2, now+3]` month window. Trigger the partition maintenance job. |

## Key Runtime Configuration Flags
- `RECON_SKIP_FALLBACK=false` (default): enables automatic clearing-house retry queuing on `NP-5037`.
- `LEDGER_STRICT_CURRENCY=true`: rejects non-ISO-4217 currency codes before database insertion.
- `WEBHOOK_SIGNING_ALGO=HMAC-SHA256`: signature algorithm used for outbound merchant webhooks.
- `ARCHIVE_RETENTION_MONTHS=18`: hot PostgreSQL retention window before Parquet export to S3 Glacier Deep Archive.
- `CB_HALF_OPEN_SEC=45`: cooldown seconds before a tripped circuit breaker sends a half-open probe.
