# Interactive app: Railway, Supabase and OpenRouteService

<!-- AUTH-ORIGINAL-LIVE-UPDATE-20261106 -->
**Live owner Auth update:** fresh owner login was observed in the independent browser; authenticated reload preserved the rendered original plan ID/hash. Actual Sign out returned to the login form, and reload stayed signed out. [Browser evidence](../reports/hosted_acceptance_20261106/auth-original-browser-check-01.json). This passes the original-plan context only. Accepted-child Auth and actual iPhone keyboard footage remain pending; no acceptance/restore actions were performed.


<!-- HOSTED-LIVE-OBSERVATION-20261106 -->
> **November 6 live observation:** an existing Railway backend is online at
> `https://itinerary-api-production-19d3.up.railway.app`, reports `ready` on build
> `9984fb6d156c6b90`, and has an existing authenticated owner session. Railway
> shows an active successful deployment with one replica. This observation
> supersedes older statements below that no backend had been deployed; this
> run did not create resources or alter billing. Fresh owner sign-in/out and
> physical iPhone keyboard evidence are still pending. A matching 20-file Pages
> export is prepared locally, but Pages has not been replaced. See the
> [live acceptance record](../reports/hosted_acceptance_20261106/README.md).


This repository now has a separate hosted entry point, a PostgreSQL durability
adapter, Supabase owner sign-in, an OpenRouteService adapter, and a gated GitHub
Pages export. This is deployment preparation. The owner has since created the
free Supabase project and its private schema/RLS and Auth settings have been
configured. Railway/backend acceptance and a new public deployment remain
outstanding; no paid service has been provisioned.

November5 current checkpoint:sourceacecffa0/1,012 pinned files retains build9984.
Qualification06 of the seven-path QA correction passes3,205 affected units across
51 modules,unchanged6,313 collected IDs,both531-file global quality checks,and
byte equality of all299 packaged runtime inputs. Registered14 is terminal
FAILED:72 child cases pass and23 cleanups verify,but strict root coverage still
has recorded action-evidence gaps. The broader retained192-action diagnostic
passes182 and fails10;those findings now have reviewed corrections and338-case
GREEN evidence. Fresh two-context native preflight now passes both cases and all
194 strict control-journey checks,with zero provider calls and verified cleanup.
P05's historical-snapshot quality failure remains preserved. Qualification06
passes;fresh registered15 all72/23 is RUNNING. Actual whole verification and FINAL
qualification remain required before downstream acceptance.
[Current findings](../reports/e2e1_acceptance_20261101/qa_harness_corrections_20261105.md).
Paid/official/real-PG/ORS/hosted acceptance and deployment remain pending.

Earlier source55e7064b/1,012 pinned files retains build9984.
A three-file recorder/regression repair passes actual2-case red/green validation.
Qualification04 now passes3,205 affected units across51 modules,with6,313 collected
identities,531-file quality/source/archive checks and299 packaging inputs verified.
Fresh registered14 whole72/23 started16:00UTC;its later failed result is recorded above.
A separate one-request Chinese model probe passes typed interpretation only.
The prior8977 source passes3,203 units across51 affected acceptance-tool modules;
its collection retains6,200 baseline identities plus111 additions,zero removals.
The [immutable prequalification](../reports/e2e1_acceptance_20261101/harness-delta-pre-native-03/prequalification.json)
verifies8977 source/archive,531-file quality and all299 packaging inputs.
Registered13 is terminal FAILED on8977:69/72 independently verified,with three
browser bodies passing but failing strict chronology checks. All23 process/port
cleanup checks pass;source,helpers and archives are unchanged. The reviewed
recorders are now corrected,without production or consumer changes. The failed
whole13 is preserved,and a fresh whole72 is required on the repaired source.
The6,193PASS/7SKIP full regression remains a separate D436 baseline;full-current
offline bodies were not all rerun. Registered12's71/72 failure remains preserved.
Paid/official checks,Linux startup/real-PG,hosted Auth and device acceptance remain
ahead of backend publication.

The existing Pages site remains in place until a real backend is configured and
the explicit publish workflow passes. The initial deployment is a private,
single-owner research prototype, with one backend worker and one replica.

The owner's rollout decision is to retain GitHub Pages, prepare the
free Supabase database and ORS key first, and retain Railway. The earlier
registration-wait assumption was superseded by the [official reopening notice](https://status.railway.com/incident/O1VGXWU5),
updated November 2 at 19:19 UTC: new accounts can be created without a credit
card, but new customers need Hobby or Pro before deploying; free trial
deployments remain unavailable. The [public recheck](../reports/e2e1_acceptance_20261101/railway-availability-recheck-20261105.json)
changed no account or billing setting. Specific paid-hosting approval is still
required after local readiness and a concrete cost preview. Do not switch
hosting providers as part of the CI repair. A
Render migration is an optional later decision only if an urgent launch makes
waiting unsuitable. Publish only after the backend's live acceptance checks pass.

The [November 4 network notice](https://status.railway.com/incident/QBCLHG1V)
also reports access affected from some external networks. This computer's
connectivity has not been tested; do not classify a possible network block as
an application regression without evidence.

Historical source796b/1,012 files has [qualified resumed offline evidence](../reports/e2e1_acceptance_20261101/regression/full12-resumed-finalization-02/full-execution.json):
6,171 passed,7 skipped and0 failures/errors across6,178 exact-once identities.
[Independent audit](../reports/e2e1_acceptance_20261101/full12-controller-interruption-01/recovery-audit.json)
verified source/harness equality,531-file post-format checks and133 retained files.
Original controller/recovery failures remain preserved; no uninterrupted-run or
current-source GitHub CI claim is made.

The [current9984 Linux image/import check](../reports/e2e1_acceptance_20261101/local-linux-image-9984fb6d156c6b90/20261105T021504Z-ecc19a2e/receipts/execution.json)
passes:299 context files,45 packages, UID/GID10001, pip check0, no network in the
import probe, no app construction or PostgreSQL/provider calls. Image ID is
`sha256:464056d6a7c24afa3a057b8e346becac8c444bf3f96e0694fc8266c61153483c`.
[Current actual startup is deferred](../reports/e2e1_acceptance_20261101/local-linux-startup-9984-deferral.json)
until fresh whole72/23 passes. Paid website, official positive guide, real hosted
Auth and physical-device checks remain separate. No public backend or paid
hosting service has been provisioned.

Historical attempt10 started at 2026-11-05 02:36 UTC; its 03:00 UTC checkpoint
was22 cases across seven suites passed. It later ended with70 passes and two
pre-browser failures. A [static screenshot/source review](../reports/e2e1_acceptance_20261101/registered-10-overlay-css-triage-hooke.md)
identified legend/attribution overlap; it is recorded before repair and remains
an open UI issue. That attempt's source and failed observations remain retained.

The subsequent [capability-controls setup failure](../reports/e2e1_acceptance_20261101/registered-10-tempbase-finding-before-fix.json)
blocks whole72 qualification and downstream paid/official launch. Both cases
stopped before browser construction because the launcher omitted the required
workspace temporary base. Retain the failed attempt and the strict safety
guard; a new launcher attempt is being prepared without production changes.

Attempt10 is terminal with70 passed,2 pre-browser failures,all23 suite cleanups
verified and unchanged source/helper/archive identities. Attempt11 started
November 5 at04:40 UTC on796b/1,012 files/build9984. Its [actual temporary-base
probe](../reports/e2e1_acceptance_20261101/registered-11-temp-preflight.json)
passes. Attempt11 is now failed:56 raw cases passed,one failed,15 not run;
55 cases belong to12 fully passed suites. The [bootstrap finding](../reports/e2e1_acceptance_20261101/bootstrap11-finding-before-fix.md)
records a local cancelled map read with insufficient request metadata. Repair
and current-source revalidation are pending. No fresh-whole PASS,paid provider
result or new backend deployment is claimed.

Five completed unit-test caches were removed after the audit, totaling4,015,219,757
logical file bytes. Source, accepted state and all retained evidence remain.
The [sixth cache was subsequently removed](../reports/e2e1_acceptance_20261101/full12-controller-interruption-01/remaining-c-cleanup02-verification.json):
5,838 files and665,871,759 logical bytes,with source and133 evidence pairs
verified unchanged before edits. Required PBF/map data remain preserved.

The latest [3 November routing-repair image](../reports/e2e1_acceptance_20261101/local-linux-image-17a992bf69b154e1/README.md)
builds as `17a992bf69b154e1` and passes network-disabled import/package checks
as UID10001. Only runtime.py and api.py differ from the earlier299-file context.
The [4 November input recheck](../reports/e2e1_acceptance_20261101/local-linux-image-17a992bf69b154e1/current-input-recheck-20261104.json)
found all299 retained input originals unchanged at that checkpoint; no extra
context copy was made. A subsequent interest-inspector overlap fix changes
app.js and the product build to `9984fb6d156c6b90`. The17a image therefore predates
that fix and must be rebuilt from the final verified source before release.
Actual hosted startup on this image waits for the new full regression; the
preceding71f5 startup below is a separate retained baseline. The current repair
passes171 affected checks and one actual map add/relocate/two-Undo journey;
full interaction and official-source replan acceptance remain open. No public
backend or hosting resource was created by these local checks.

The earlier [2 November local Linux package check](../reports/e2e1_acceptance_20261101/local-linux-packaging-71f5b487345dfa2f/local-image-results.md)
verifies image `itinerary-hosted-release:71f5b487345dfa2f` on Linux/amd64. Its
computed build fingerprint matched the captured71f5 source; it runs as UID/GID 10001,
and all 45 installed packages pass `pip check`. The network-disabled smoke
imports the real API and hosted modules without constructing an application.
This establishes packaging and import compatibility; application startup,
PostgreSQL integration, constrained-memory capacity, live owner authentication,
and backend publication have separate acceptance gates. Current
software/browser acceptance status is recorded in the
[integration report](../reports/e2e1_acceptance_20261101/README.md).

The [3 November UTC actual local startup](../reports/e2e1_acceptance_20261101/local-linux-hosted-startup-71f5b487345dfa2f/verification.json)
now runs this exact image and unchanged hosted launcher with a real local TLS
PostgreSQL server and nonsuperuser owner. Readiness arrives in6.813 seconds;
public assets, CORS, owner sign-in refusal and backing namespace checks pass.
The app runs as UID10001 with a1GiB limit; observed idle cgroup peak is383.21MiB,
including measurement processes. Both task containers are removed. Two prior
setup failures remain retained; only the local harness changed. This baseline
uses synthetic settings and no external provider, whole-trip solve or real
Supabase authentication. It does not establish512MiB free-tier capacity or
public deployment readiness.

Local acceptance additionally requires the pinned raw source
`docker/osrm/data/california.osm.pbf` (SHA256
`5a8313f8631a1ffceb837a6b3a5049f486bcbbdb0b786796ddb0df898565a85e`)
as well as the existing derived OSRM graph and provenance. This is a required
verification input, not a disposable cache. Removing it leaves routing operational
but correctly blocks source-identity verification. The exact original has been
[recovered and reverified](../reports/e2e1_acceptance_20261101/pbf-recovery-targeted-inventory/preflight-pass.json).
Keep it outside the hosted image; the hosted ORS architecture does not need
this local audit dataset.

```mermaid
flowchart LR
  Visitor[Browser on GitHub Pages] -->|Email and password| Auth[Supabase Auth]
  Auth -->|Access token| Visitor
  Visitor -->|HTTPS API and bearer token| API[Railway FastAPI: one worker]
  API -->|Verify user and owner UID| Auth
  API -->|Private TLS connection| PG[(Supabase PostgreSQL)]
  API -->|Server key and bounded requests| ORS[OpenRouteService]
  Visitor -->|Attributed raster map tiles| OSM[OpenStreetMap]
  API -. Explicit paid opt-in only .-> LLM[OpenAI]
```

## Cost recommendation

Official plan,resource-price,usage-limit and Supabase-pausing documentation was
rechecked November5 at13:45UTC. These published limits are not measurements of
this app's monthly usage or access to the owner's billing account.

Keep local development and the existing Pages site while backend acceptance
finishes. The November2 availability notice requires Hobby or Pro for a new
customer's deployment; a free trial deployment is currently unavailable. Prepare
measured resource use and a$5–10 Hobby cost preview before asking the owner to
approve a paid commitment. Supabase Free remains the database choice;Pro starts
above this project's entire budget.

| Service | Initial choice | Important limit |
| --- | --- | --- |
| GitHub Pages | Existing public repository site | Static files only; the browser calls the backend |
| Railway | Not provisioned; paid-hosting approval pending | New-customer deployment currently requires Hobby or Pro under the dated availability notice |
| Railway, if later approved | Hobby: $5 minimum/month, including $5 of usage | Additional usage can raise the bill; target $5–10 total after measuring the app |
| Supabase | Free | 500 MB database, 5 GB egress; inactive projects can pause after one week |
| OpenRouteService | Public free Standard key | Owner-account remaining quota is unverified; app controls cap30 combined requests/minute and500/rolling day |
| OpenAI | Disabled in hosted defaults | Enabling the live adapter makes model requests separately billable |

Railway bills RAM at $10/GB/month, CPU at $20/vCPU/month and egress at $0.05/GB.
For illustration, 0.5 GB average RAM, 0.05 average vCPU and 10 GB egress is about
$6.50/month on Hobby before taxes or other charges. These are assumed average
loads, not a measured bill or a service guarantee. One GB average RAM alone uses
the $10 budget. The Hobby minimum includes its usage allowance rather than
adding another $5 to that example. See [Railway plans](https://docs.railway.com/pricing/plans)
and [Supabase pricing](https://supabase.com/pricing).

Before an approved paid launch, set Railway's compute email alert to $5 and hard
limit to $10 in Workspace Usage. The documented minimum compute hard limit is
$10. Reaching it takes workloads offline; it is a cost protection, not an uptime
guarantee or a cap on unrelated OpenAI bills, taxes, or other services. Set
Railway Agent usage to zero and do not use its agent for deployment. Enable
Serverless under service Settings → Deploy to reduce idle costs. Avoid uptime
pings that keep a sleeping app awake. See [cost control](https://docs.railway.com/pricing/cost-control)
and [usage-limit rules](https://docs.railway.com/cli/usage).

## What is implemented

- `scripts/run_hosted_app.py` is the explicit Internet-facing launcher. The
  ordinary local launcher retains its loopback restrictions.
- `hosted.py` verifies API access through Supabase Auth and requires the configured
  owner's user ID. Successful sign-in by another account does not grant access.
  The interface offers sign-out without deleting saved itineraries or drafts.
- Only the backend origin, Supabase project URL and publishable/legacy anonymous
  key reach browser configuration. Secret keys, database passwords, routing keys
  and OpenAI keys stay on the backend. Service-role keys are rejected by the
  public exporter and hosted settings.
- `postgres_state.py` persists the existing atomic JSON/JSONL state in a private
  PostgreSQL schema. The filesystem is a fresh cache restored on startup. This
  preserves existing plan, decision, conversation, workspace and replay formats
  without pretending the ephemeral Railway disk is durable.
- Each API request is serialized, holds a database namespace lock, and commits
  changed files before its response is sent. A stale database revision or failed
  commit makes that process unusable until restarted; it does not silently
  overwrite newer state. The adapter bounds state to 4,096 files, 8 MiB per file,
  and 64 MiB total per owner namespace, below the free database allowance.
- Health checks verify runtime/database readiness without using ORS or OpenAI.
  "Configured" routing health does not claim that a live provider request passed.
- The hosted map uses the small vendored MapLibre runtime and standard OSM raster
  tiles, avoiding a large PMTiles download or a separate OSRM server. Attribution,
  a valid referrer and ordinary HTTP tile caching are retained. Do not add bulk
  downloads, offline prefetch or a tile proxy. The public tile service has no SLA;
  see the [OSM tile policy](https://operations.osmfoundation.org/policies/tiles/).
- Hosted interest exploration uses the labelled bundled catalog or previously
  saved online places. Its shared public Overpass lookup is disabled: that public
  endpoint is not a suitable discovery backend for a deployed app. Coverage is
  therefore bounded, particularly for new destinations. Local research mode
  retains its throttled lookup. See the [Overpass usage guidance](https://dev.overpass-api.de/overpass-doc/en/preface/commons.html).
- `ors_runtime.py` supports snapping, road directions and distance/time matrices.
  Coordinates and road provenance are validated throughout map edits and trip
  replanning. The same optimizer consumes provider-derived costs; the LLM still
  proposes typed changes and cannot bypass the evaluator or acceptance step.
- The ORS adapter limits the app to 30 combined requests/minute and 500 requests
  per rolling day, with bounded cached responses. Budget/cache records are
  persisted with app state. These limits are conservative app controls, not
  reserved provider quotas; other uses of the same key and a crash during an
  external request still count at the provider. Large new replans can exhaust
  the allowance, at which point the app reports a routing limit instead of
  inventing road evidence.
- The exporter keeps relative assets and query routes such as
  `/?view=map`, which survive reloads under the repository's Pages subdirectory.
  Publishing requires `/healthz` to report the same source build fingerprint.
  A missing setting or old backend stops the workflow before replacing Pages.

ORS now uses `https://api.heigit.org/openrouteservice/v2/...`. The earlier
`api.openrouteservice.org` host is deprecated. See the
[migration notice](https://ask.openrouteservice.org/t/deprecating-api-openrouteservice-org-in-favour-of-api-heigit-org/7912),
[current account plans](https://account.heigit.org/info/plans), and
[API restrictions](https://openrouteservice.org/restrictions/).

## Account and deployment steps

These steps require owner-controlled accounts. Do not paste secret values into
Git, browser configuration, an issue, a report, or a chat message.

1. Create a free Supabase project. In its SQL editor, run
   [`deploy/supabase/001_itinerary_state.sql`](../../deploy/supabase/001_itinerary_state.sql).
   The schema is private; anonymous and authenticated browser roles have no
   direct table access. Keep its database connection string private.
2. In Supabase Auth, disable public sign-ups and create one email/password user
   for the owner through the dashboard. Set `HOSTED_OWNER_ID` to that user's UUID.
   Set the Auth Site URL to the existing Pages project URL. Public registration
   and password recovery are disabled by default. To enable them, configure
   [custom SMTP](https://supabase.com/docs/guides/auth/auth-smtp) and keep email
   confirmation enabled. Add the exact Pages and Railway app email callback URLs
   with `?auth=signup` and `?auth=recovery` to the Supabase redirect allowlist.
   Set `HOSTED_ALLOW_SIGNUP=true` and/or `HOSTED_ALLOW_PASSWORD_RECOVERY=true`
   and regenerate the Pages configuration with the corresponding flags. Open
   the email in the same browser that requested it to complete the PKCE flow.
   New accounts have separate saved workspaces and use the deterministic Copilot.
3. Copy the Supabase **session pooler** connection string (port 5432) for Railway
   if IPv4 connectivity is needed. Free direct connections use IPv6. URL-encode
   the database password. TLS `sslmode=require` is enforced at minimum;
   `verify-full` with a configured CA is preferable. The adapter disables prepared
   statements. See [connection methods](https://supabase.com/docs/guides/database/connecting-to-postgres).
4. Create a free HeiGIT/ORS account and obtain a Standard key. Do not assume
   eligibility for the higher-quota Collaborative plan. Put the key only in
   Railway's private service variables.
5. Create a Railway Free project and connect this repository's release branch.
   The root Dockerfile packages the three registered immutable demo runs and
   required route evidence, without notebooks, local sessions, OSRM or PMTiles.
   Do not add a Railway database or volume: Supabase is the state authority.
   Use one replica and one worker; set health-check path `/healthz`.
6. Supply variables from [`deploy/hosted.env.example`](../../deploy/hosted.env.example).
   Generate the Railway HTTPS domain and set `HOSTED_API_ORIGIN` to that exact
   origin. Set `HOSTED_FRONTEND_ORIGIN=https://ztang-yit-xiaang.github.io`, without
   the repository path. Keep `PRODUCT_COPILOT_ADAPTER=deterministic` and
   `HOSTED_ENABLE_PAID_OPENAI=false`.
7. The reviewed infrastructure declaration is `.railway/railway.ts`. It declares
   the app service only, with private values preserved. Current Railway uses its
   TypeScript infrastructure format; do not substitute an obsolete
   `railway.toml` recipe for a new service. Review the SDK's plan before any apply.
   Applying it creates resources and remains an owner-controlled action. See
   [Railway infrastructure-as-code](https://docs.railway.com/infrastructure-as-code).
8. Verify the backend's `/healthz`, owner sign-in, map display and saved workspace
   after restarting the service. Perform one explicitly approved ORS route test;
   a configured adapter and mocked contract tests do not prove real credentials,
   provider access or regional route availability. Do not enable paid OpenAI as
   part of this free-hosting smoke test.
9. In GitHub repository or `github-pages` environment variables, set only
   `HOSTED_API_ORIGIN`, `SUPABASE_URL`, and `SUPABASE_PUBLISHABLE_KEY`. Select the
   same source revision used by Railway and manually run **deploy interactive app
   pages**. The existing Pages branch setting remains `gh-pages` at `/`.
10. At the public Pages URL, check sign-in, query-route reload, map zoom/pan,
    interest settings, one evaluated edit, evidence download, sign-out and
    sign-in, then verify state again after a Railway restart. Save actual live
    receipts before calling the deployment accepted.

## Recovery and practical limits

The deployment defaults to owner-only access and one backend process. Keep one
worker and one replica. Database revision fencing rejects a stale overlapping
instance; it does not merge independent in-memory workspaces. Deploy with the
old instance drained, then restart once if a stale revision is reported. When
registration is enabled, each confirmed user has a separate database namespace.
The service keeps the owner workspace and one other workspace in memory, and
restores other accounts from PostgreSQL as needed. Confirm live email delivery
and measure routing quota and memory use before opening public registration.

Hosted chat currently buffers the response until its database commit succeeds.
The browser receives the final event sequence at completion rather than a live
token stream. Responses are bounded to 16 MiB. Long solver/provider work can also
hit request timeouts or a low-memory limit. Free-tier capacity must be measured
under real use; do not infer acceptable peak memory from a healthy idle process.

The final local Linux image completed startup, owner-bound API access, a saved
selection and PostgreSQL restart restoration under a 512 MiB container limit.
Its observed process peak was 318.62 MiB for that small test. No whole-trip solve
or live provider request was included. The subsequent
[offline capacity probe](../reports/offline_readiness_20261031/README.md) ran
real core startup and 7/10/14-day MILPs with synthetic route costs under 512 MiB;
none was OOM-killed, and the largest observed cgroup peak was 498.37 MiB. This
leaves little measured headroom and excludes live providers, database response
buffering and the complete replan/evaluation pipeline. It does not establish
that the free memory limit is sufficient for every hosted optimizer request.

Supabase may pause an inactive free project; resume it in the dashboard, then
restart Railway to restore the cache. Do not run artificial traffic to evade
free-tier inactivity rules. Free service plans provide limited recovery options;
make owner-controlled database backups before relying on important plans. See
[free project pausing](https://supabase.com/docs/guides/platform/free-project-pausing).

ORS supplies road routing, not ferry schedules, park opening guarantees or live
wildfire clearance. Existing curated ferry evidence remains distinct from road
legs. OSM tiles and nearby-place services can fail independently; saved catalog
fallbacks must remain visibly labeled.

If a new frontend/backend version fails, restore both to the same previous source
revision and rerun the gated export. The legacy Pages snapshot before this work
was `5f245cc3dda512a94257f2060abd78f0e9100d55`; preserve that history. Do not
reset or delete the Supabase namespace to repair a frontend deployment. Restore
state from a reviewed backup only when necessary and with explicit approval.

Current executed checks and their limits are recorded in the
[release verification report](../reports/full_app_release_20261029/README.md).
