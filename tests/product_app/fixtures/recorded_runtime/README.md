# Recorded runtime test inputs

These compressed files are exact copies of historical public-demo receipts
used by Python verifier and Node presentation tests. The index records each
original path, byte count, SHA-256, and compressed-file identity. Readers check
both compressed and decompressed bytes. Gzip blobs are deduplicated by content.

They are unit-test fixtures, not proof that the current website works. Historical
schema, capability, and source mismatches are intentionally retained as negative
examples. The selection-generation fixture exercises that specific source guard;
it does not certify the historical fourteen-case browser bundle.

Fresh acceptance still requires the real-server browser suite and its independent
verifier. Original result directories are not modified or required by these tests.

The `cua_capture_recovery_20261031_v1` subset adds ten credential-safe HTTP
captures from actual CUA browser actions on a disposable real application,
build `d50d8ba9ec56a322`. They cover runtime replacement/acceptance and typed
duration, time-window and role previews. `test_browser_capture_replay.py` supplies
these inputs to all three existing Node contracts, including their adversarial
mutations. Role transport signing uses a synthetic unit key; the original
browser's signature validation is documented separately. These fixtures become
recorded unit inputs after capture and do not certify a later source build or
the complete E2E-1/browser gate. Provenance is in
`docs/reports/browser_capture_recovery_20261031/portable-captures.json`.

## Provider data omitted from the portable pack

The two historical `provider_exact_llm_io.json` entries are omitted. Their
recorded OpenAI outputs, provider identifiers and usage are not published as
portable unit inputs. The private originals remain retained separately.
Historical manifests can still name those omitted documents; this pack is not a
complete replayable or independently passing browser bundle.

The unit helpers in `test_e2e1_live_copilot_evidence.py` generate synthetic exact
request/response envelopes at test time. Their output text, usage and transport
times are invented unit values, never live model or billing evidence. The V1
helper uses `../copilot_legacy_public_contract.json`: project-authored historical
instructions/schema and the approved public seven-day demo context, with its
session replaced by a placeholder. This golden input is necessary to exercise
the unchanged historical hash allowlist; it contains no provider response,
conversation, owner session ID, headers or credentials. Combined staging tests
use the existing synthetic typed output and current server-receipt fixture,
preserving strict legacy-envelope rejection. Credential scanning covers both
the remaining decompressed pack and the generated synthetic I/O.
