# Integration guide — HTTP API

This document is for **backend engineers** integrating a client or legacy system with the face-recognition **hub** (`production/server/app.py`). You do not need to read application source if you follow this spec.

| Item | Value |
|------|--------|
| **Base URL** | `http://<HUB_HOST>:<PORT>` (default port **5000**) |
| **JSON POST bodies** | `Content-Type: application/json` |
| **CORS** | Enabled for browser clients on other origins |

**Model of operation:** Clients **register** users (user ID + face image), then **verify** by sending a face image. The hub performs **1:N identification**: it compares the probe to **all** enrolled templates and returns the **best** match if similarity is above a server-side threshold. There is **no** “claimed identity” field on `/verify`.

---

## Response shape conventions

- **`/verify`** uses `match`, `name`, `score`, and usually `message` on success paths. Validation errors may use `success` + `message` (HTTP 400).
- **`/api/register`** and **`/api/delete_user`** use `success` + `message` for outcomes.
- **`/api/dashboard`** always returns HTTP 200 with a JSON object (even if the database is missing or unreadable—fields may be empty or zero).

Treat any **HTTP 5xx** as a transport or server failure: retry with backoff where appropriate, and log the response body.

---

## Audit trail: `activity_log.xlsx` (not an HTTP API)

The hub appends rows to **`server/data/activity_log.xlsx`** on the server filesystem. Integrators do **not** call an endpoint for this file; it is for **operators and compliance** who can copy or archive the workbook from the hub.

| Column | Typical content |
|--------|------------------|
| Timestamp | Server local time when the row was written |
| Event | `Verification`, `Registration`, or `Deletion` |
| User ID | Matched user, `No Match` for failed verification, submitted ID for registration, deleted ID for deletion |
| Similarity Score | Set for verification; often blank for registration/deletion |
| Match | `True` / `False` (string) for verification and registration outcome |
| Threshold Used | Logged on verification (e.g. `0.8` when exposed by the engine) |
| Notes | e.g. latency (`Verification`), API message (`Registration`), what was removed (`Deletion`) |

**Every** successful `/verify` handler path that completes normally produces a **Verification** row (including non-matches). **Registration** logs one row per `/api/register` call (success or business failure). **Deletion** logs after a successful user delete.

---

## 1. `POST /verify`

### Purpose

Accept one face image (base64). Detect a face, compute an embedding, find the **closest** enrolled user. Return whether that match is accepted (`match: true`) or rejected (`match: false`).

### Request

| Header | Value |
|--------|--------|
| `Content-Type` | `application/json` |

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `image` | string | Yes | Raw base64 **or** data URL prefix `data:image/...;base64,` |

**cURL example**

```bash
curl -sS -X POST "http://HUB_HOST:5000/verify" \
  -H "Content-Type: application/json" \
  -d '{"image":"data:image/jpeg;base64,/9j/4AAQSkZJRg..."}'
```

**Minimal JSON body**

```json
{
  "image": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
}
```

### Responses (examples)

**HTTP 200 — match accepted**

```json
{
  "match": true,
  "name": "Jane_Doe",
  "score": 0.87,
  "message": "Access Granted"
}
```

**HTTP 200 — no acceptable match**

```json
{
  "match": false,
  "name": "Unknown",
  "score": 0.32,
  "message": "Unknown Face"
}
```

**HTTP 200 — business rejection (examples; exact `message` depends on server logic)**

```json
{
  "match": false,
  "name": "Unknown",
  "score": 0.0,
  "message": "Database empty."
}
```

```json
{
  "match": false,
  "name": "Unknown",
  "score": 0.0,
  "message": "No face detected."
}
```

**HTTP 400 — not JSON**

```json
{
  "success": false,
  "message": "Request body must be JSON"
}
```

**HTTP 400 — missing image**

```json
{
  "success": false,
  "message": "Missing image payload"
}
```

**HTTP 400 — image bytes invalid for OpenCV**

```json
{
  "match": false,
  "message": "Decode failed"
}
```

**HTTP 500 — uncaught error (example)**

```json
{
  "match": false,
  "message": "..."
}
```

### Edge cases and failure scenarios

| Scenario | Typical outcome |
|----------|------------------|
| Body is form data or empty | **400** — not JSON or missing `image`. |
| `image` is whitespace-only string | **400** — missing image. |
| Base64 decodes but is not a valid image | **400** — `Decode failed`. |
| Valid image, no face found | **200**, `match: false`, message like `No face detected.` |
| No users enrolled | **200**, `match: false`, `Database empty.` |
| Wrong HTTP method (e.g. GET) | **405** (Flask default; body may not be JSON). |
| Very large JSON body | Risk of timeout or memory pressure; cap image size client-side. |
| `score` interpretation | Server uses cosine-style similarity on normalized embeddings (roughly \([-1,1]\) but often positive for faces). Do not assume a fixed threshold client-side. |
| **Side effect** | Each completed request appends a **Verification** row to **`activity_log.xlsx`** on the hub (`User ID` column shows the matched name or **`No Match`**). |

---

## 2. `POST /api/register`

### Purpose

Enroll **one** face template for a `user_id`. The server may store **multiple** embeddings per user if you call register repeatedly. Images may also be written to an on-disk gallery relative to the hub process (see `DEPLOYMENT.md`).

### Request

| Header | Value |
|--------|--------|
| `Content-Type` | `application/json` |

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `user_id` | string | Yes | Non-blank after trim; server sanitizes to alphanumeric, space, `_`, `-`. |
| `image` | string | Yes | Same rules as `/verify`. |

**cURL example**

```bash
curl -sS -X POST "http://HUB_HOST:5000/api/register" \
  -H "Content-Type: application/json" \
  -d '{"user_id":"EMP-10042","image":"/9j/4AAQSkZJRg..."}'
```

**JSON body**

```json
{
  "user_id": "EMP-10042",
  "image": "/9j/4AAQSkZJRg..."
}
```

### Responses (examples)

**HTTP 200 — success**

```json
{
  "success": true,
  "message": "User EMP-10042 registered successfully.",
  "embeddings_stored": 2
}
```

**HTTP 200 — failure (still 200; check `success`)**

```json
{
  "success": false,
  "message": "No face detected in registration photo."
}
```

```json
{
  "success": false,
  "message": "Multiple faces detected! Please ensure only one person is in the frame."
}
```

```json
{
  "success": false,
  "message": "Invalid user ID."
}
```

**HTTP 400 — validation**

```json
{
  "success": false,
  "message": "Request body must be JSON"
}
```

```json
{
  "success": false,
  "message": "Missing user_id payload"
}
```

```json
{
  "success": false,
  "message": "Missing image payload"
}
```

**HTTP 500 — e.g. corrupt base64 or server error**

```json
{
  "success": false,
  "message": "..."
}
```

### Edge cases and failure scenarios

| Scenario | Typical outcome |
|----------|------------------|
| `user_id` only spaces | **400** — missing user_id. |
| `user_id` becomes empty after sanitization | **200**, `success: false`, `Invalid user ID.` |
| More than one face in image | **200**, `success: false`, multiple-faces message. |
| No face | **200**, `success: false`, no-face message. |
| Invalid base64 | Often **500** with exception text — validate base64 client-side. |
| Decode succeeds but not an image | OpenCV may still run; unpredictable face detection result. |
| **Integrator must** | Use the **exact** stored key returned by `/api/dashboard` for delete, if sanitization changed the ID. |
| **Side effect** | Each request appends a **Registration** row to **`activity_log.xlsx`**. The `User ID` column reflects the **submitted** `user_id` in the JSON body, which may differ slightly from the sanitized key stored in `database.pkl`. |
| **Side effect** | On success, images are written under **`gallery/<sanitized_user_id>/`** on the hub (under the `production/` working directory). |

---

## 3. `GET /api/dashboard`

### Purpose

Return enrollment statistics, a **paginated** filtered user list, and up to **10** recent **successful** verification events (held **in memory** on the hub since last process start).

### Request

No body. Query parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `page` | `1` | Page number (1-based). |
| `search` | *(empty)* | Case-insensitive substring filter on `user_id`. |

**cURL example**

```bash
curl -sS "http://HUB_HOST:5000/api/dashboard?page=1&search=jane"
```

### Response example (HTTP 200)

```json
{
  "last_update": "2026-04-11 14:32:01",
  "user_count": 120,
  "match_count": 5,
  "recent_logs": [
    {"name": "Jane_Doe", "time": "14:31:02", "score": 0.8734}
  ],
  "users": [
    {"user_id": "Jane_Doe", "date": "Stored"}
  ],
  "current_page": 1,
  "has_next": false
}
```

**Field reference**

| Field | Meaning |
|-------|--------|
| `user_count` | Total keys in `database.pkl` (before search). |
| `match_count` | Count of users **matching** `search` (name is historical; not “verify hits”). |
| `users` | Up to 10 rows for **current page** from filtered list. |
| `has_next` | `true` if another page exists after `current_page`. |
| `recent_logs` | Last 10 successful matches; **lost on hub restart** (unlike **`activity_log.xlsx`**). |
| `last_update` | Filesystem mtime of `database.pkl`, or `"Never"` if missing. |

### Edge cases and failure scenarios

| Scenario | Behavior |
|----------|----------|
| `database.pkl` missing | `user_count` 0, `users` empty, `last_update` `"Never"`. |
| Corrupt/unreadable pickle | Error logged server-side; response may show zeros/empty lists. |
| Invalid `page` (e.g. 0 or negative) | Python may treat as slice offset; prefer sending `page >= 1`. |
| Non-integer `page` | **500** possible if conversion throws. |
| Huge user list | Use `page` + `search`; responses stay small (10 users per page). |

---

## 4. `POST /api/delete_user`

### Purpose

Remove one user from the hub:

1. Delete their embeddings from **`server/data/database.pkl`** (required for success).
2. If **`production/gallery/<user_id>/`** exists, delete that folder and all enrollment images inside it.
3. Append a **`Deletion`** row to **`server/data/activity_log.xlsx`**.

If the user id is **not** in `database.pkl`, the API returns **404** and **does not** remove a gallery folder (avoids deleting disk data when the key is wrong).

### Request

| Header | Value |
|--------|--------|
| `Content-Type` | `application/json` |

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `user_id` | string | Yes | Must match the key in the database (as shown in dashboard). |

**cURL example**

```bash
curl -sS -X POST "http://HUB_HOST:5000/api/delete_user" \
  -H "Content-Type: application/json" \
  -d '{"user_id":"Jane_Doe"}'
```

**JSON body**

```json
{
  "user_id": "Jane_Doe"
}
```

### Responses (examples)

**HTTP 200 — deleted (embeddings + gallery removed)**

```json
{
  "success": true,
  "message": "User 'Jane_Doe' deleted from: embedding database, anchor gallery."
}
```

**HTTP 200 — deleted (embeddings only; no gallery folder)**

```json
{
  "success": true,
  "message": "User 'Jane_Doe' deleted from: embedding database."
}
```

(Exact wording lists what was actually removed, e.g. `embedding database` and/or `anchor gallery`.)

**HTTP 400 — missing id**

```json
{
  "success": false,
  "message": "User ID required"
}
```

**HTTP 404 — not in database**

```json
{
  "success": false,
  "message": "User not found."
}
```

**HTTP 500 — malformed body or server error**

```json
{
  "success": false,
  "message": "..."
}
```

### Edge cases and failure scenarios

| Scenario | Typical outcome |
|----------|------------------|
| Wrong `Content-Type` or non-JSON body | **500** possible (`request.json` is `None`). Always send JSON. |
| `user_id` present but not in DB | **404**. |
| `database.pkl` missing | **404** — user not found. |
| Typo vs sanitized register ID | **404** — use dashboard’s `user_id` string exactly. |
| **Side effect** | Successful delete appends **`Deletion`** to **`activity_log.xlsx`**. |
| Orphan **`gallery/`** folder | Possible if someone deleted DB keys manually; **404** delete will not remove disk-only data. |

---

## Quick integration checklist

1. Set **`HUB_HOST`** and **`PORT`** for your environment (dev/stage/prod).
2. Always send **`Content-Type: application/json`** on POST APIs.
3. On **`/api/register`**, treat **HTTP 200** with `"success": false` as a **business failure**, not success.
4. For **audit history**, rely on **`server/data/activity_log.xlsx`** on the hub (and backups), not the dashboard **`recent_logs`** field (in-memory only).
5. After register, confirm the **stored** user key via **`GET /api/dashboard`** before wiring delete; submitted vs sanitized IDs can differ.
6. Coordinate with ops to **back up** `database.pkl` and `activity_log.xlsx` on a schedule if required for compliance.

For install and run instructions, see **`DEPLOYMENT.md`**.
