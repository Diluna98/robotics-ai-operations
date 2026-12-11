# Security boundaries

This version is suitable for local development and a controlled private lab pilot. It is not appropriate for internet exposure or untrusted tenant workloads.

* A single shared API key protects application endpoints. Keep it out of Git and do not send it over unencrypted public networks.
* A trusted administrator registers datasets and local model weights. Job requests cannot select arbitrary filesystem paths or shells.
* YOLO model weight files should only come from trusted sources; loading serialized model weights can pose a code execution risk.
* No untrusted binary uploads or remote model URLs are accepted through the API.
* SQL parameters are bound through sqlite3 parameterized queries.
* Jobs can repeat after worker crashes; validation writes must be treated as at least once execution.
* No per user access controls, upload scanning, request rate limiting, GPU capacity reservations, or hard execution time limits exist yet.

Before a broader lab deployment, add TLS through a reverse proxy, authentication per user, secrets management, execution resource limits, audit retention, backup/restore drills, and independent threat review.

