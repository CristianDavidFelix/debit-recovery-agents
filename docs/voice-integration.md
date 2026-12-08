# Voice platform integration

How a finished collection call reaches the post-call pipeline. The voice agent itself
(the bot that makes the call) is out of scope: this project starts when the call ends.

```text
voice platform ──"call ended" event──▶ n8n ──signed CallRecord──▶ POST /webhooks/call-completed
                  (platform format)     │                          │
                                        ├ map to CallRecord        ├ verify HMAC + timestamp (401)
                                        ├ HMAC-SHA256 signature    ├ validate CallRecord (422)
                                        └ retry on failure (x3)    └ PostCallProcessor:
                                                                     saved | duplicate | queued_for_review
                                                                     (503 + Retry-After if it fails)
```

## Why n8n sits in the middle

Every voice platform sends its own "call ended" payload. The API accepts **one**
vendor-neutral shape, `CallRecord` (`src/debit_recovery/postcall/models.py`), and n8n
adapts each platform to it. Changing the platform changes a mapping in n8n, not
the API. A platform that can send `CallRecord` directly, signed as below, needs no n8n.

## The contract

`POST /webhooks/call-completed`, body `CallRecord` as JSON:

```json
{
  "external_call_id": "call-0001",
  "member_id": "M0047",
  "started_at": "2026-11-23T11:44:00",
  "duration_seconds": 161,
  "transcript": [
    {"role": "agent", "text": "Buenos días, le habla Sofía..."},
    {"role": "user", "text": "Sí, soy yo."}
  ]
}
```

Headers:

| Header | Value |
|--------|-------|
| `X-Webhook-Timestamp` | Unix time in seconds when the request was signed |
| `X-Webhook-Signature` | `sha256=` + hex HMAC-SHA256 of `"{timestamp}.{raw body}"` with `WEBHOOK_SECRET` |

Rules (implementation: `src/debit_recovery/api/signing.py`):

- The signature covers the **exact bytes** sent. Sign the string you send; do not
  serialize the JSON twice.
- Requests more than `WEBHOOK_TOLERANCE_SECONDS` (default 300) from the server clock
  are refused, so a captured request cannot be replayed later.
- Without `WEBHOOK_SECRET` the endpoint answers 503: it never accepts unsigned calls.

Responses:

| Status | Meaning | Sender should |
|--------|---------|---------------|
| 200 `saved` | Analysed, validated and stored | Done |
| 200 `duplicate` | This `external_call_id` was already received | Done (safe re-delivery) |
| 200 `queued_for_review` | Stored for a person to review | Done |
| 401 | Signature missing, wrong or expired | Fix the secret or the clock; do not retry as is |
| 422 | Not a valid `CallRecord` | Fix the mapping; do not retry as is |
| 503 | Webhook disabled, or processing failed | Retry later (`Retry-After`) |

Re-sending is always safe: processing is idempotent (ADR 0007).

## Try it without n8n

```powershell
# .env: WEBHOOK_SECRET=<any long random value>
uv run uvicorn debit_recovery.api:create_app --factory
# another terminal:
uv run python scripts/send_call.py call-0001    # 200 saved
uv run python scripts/send_call.py call-0001    # 200 duplicate
```

`scripts/send_call.py` signs exactly like n8n does in the workflow below.

## The n8n workflow

`docs/integrations/n8n-call-completed.json`. Import it in n8n (Workflows > Import
from file). Its four nodes:

1. **Webhook** (`POST /webhook/voice/call-ended`): receives the platform's event.
2. **Code**: maps the payload to `CallRecord`. It outputs `body`, the JSON string, and
   `timestamp`.
3. **Crypto** (HMAC, SHA256, hex): signs `"{timestamp}.{body}"`. The secret is **not**
   in the workflow file. Create a *Crypto* credential with the same value as
   `WEBHOOK_SECRET`, then select it in this node.
4. **HTTP Request**: sends `body` raw, with the two signature headers. It retries 3
   times, 5 s apart. Change the URL if the API is not at
   `host.docker.internal:8000` (that is the host machine as seen from an n8n container).

The platform payload the Code node expects is **illustrative**, not any vendor's real
format. `docs/integrations/sample-voice-payload.json` is that format, built from
synthetic call-0001. Use it to test the workflow:

```powershell
curl.exe -X POST http://localhost:5678/webhook-test/voice/call-ended -H "Content-Type: application/json" --data-binary "@docs/integrations/sample-voice-payload.json"
```

Verified on 2026-12-08 with n8n 3.5.4 in Docker (`docker.n8n.io/n8nio/n8n`):
- the workflow and a `crypto` credential imported from the CLI
  (`n8n import:workflow`, `n8n import:credentials`) and the workflow activated
  (`n8n publish:workflow`);
- `sample-voice-payload.json`, posted to the production webhook, reached the API
  signed, passed verification and was saved;
- posting it again returned `duplicate`.

The API ran on the host bound to `127.0.0.1:8000`, and Docker Desktop for Windows
routed `host.docker.internal` to it. On Linux, add
`--add-host=host.docker.internal:host-gateway` to `docker run`.

Not exercised: the HTTP Request node's retries (`retryOnFail`, 3 tries, 5 s apart).

To run it yourself:

```powershell
docker run -d --name n8n -p 5678:5678 -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
# open http://localhost:5678, create the owner account, import the workflow,
# create a Crypto credential with your WEBHOOK_SECRET, select it in "Sign", activate.
curl.exe -X POST http://localhost:5678/webhook/voice/call-ended -H "Content-Type: application/json" --data-binary "@docs/integrations/sample-voice-payload.json"
```

## Production notes (not implemented)

- **Durable intake.** Processing is synchronous (ADR 0008). With a slow model, or a
  platform that needs a reply in under a few seconds, store the raw event first,
  reply 202, and process from a queue.
- **Secret rotation.** Accept two secrets during a rotation window.
- **Per-platform identity.** One secret per sender lets you revoke one integration
  without touching the others.
