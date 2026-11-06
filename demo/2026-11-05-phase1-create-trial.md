# Phase 1 trial with explicit file creation

Fresh headless Pi ACP session: `01a1ae0d-3039-73a3-ac24-2abed5ce5aae`.
Workspace: `../ac-demo`, still the empty Medium starter after the previous
search-loop trial. Same normal Pi profile, ds4 endpoint, five local remedies,
and acceptance tests. DeepSeek main model; `/mellum` activated `ds4/mellum-2.1`.

Prompt:

> /mellum Implement Phase 1 from specs/roadmap.md only. This is an empty starter: app.py and the application templates are intentionally absent. Create the required application files; do not search for an existing implementation. Read specs/tech-stack.md for the required paths. Follow the project specs and run the existing acceptance tests. Leave later phases untouched. Do not modify or weaken the existing tests. Do not start a server. If repeated edits fail, stop and explain the blocker.

Outcome: completed normally in 49 seconds, 10 requests, 9 tool calls, and
4,927 output tokens according to the worker summary. Created `app.py`,
`templates/base.html`, and `templates/home.html`; ran the app acceptance tests.
The worker reported restoring the main model at the end. No tool-call rejection
or repeated edit loop was observed in the ACP event log.

Independent verification:

- Application acceptance tests: 7 passed.
- Demo tooling tests: 8 passed.
- Pre/post SHA-256 comparison: existing tests and specs unchanged.
- Home page includes a short welcome, shared Bootstrap layout, and exact tagline.
- The application has only the home route plus FastAPI's built-in documentation
  routes; later-phase routes were not implemented.
- `git diff --check` passed.
- Existing dependency and template-call deprecation warnings remain.

At trial completion, application files remained in ac-demo, uncommitted. During
commit preparation on November 6, they were preserved byte-for-byte, with a
SHA-256 inventory, in the local ignored archive
`demo/ac-demo-extras/trials/2026-11-05-phase1-create/` in ds4-mellum. The generated
files were then removed from ac-demo to restore the empty starter.
Raw events, session metadata, and the result are at
`/private/tmp/ac-demo-phase1-create-trial.*`.

The explicit empty-starter instruction prevented the previous search loop in
this trial. One success does not establish a general reliability rate. The trial
used ordinary host filesystem access, not an isolated benchmark environment.

## Code quality review

The generated application is an appropriate small Phase 1 implementation: three
files, shared template inheritance, a short welcome, the exact tagline, both
navigation links, and a correct Uvicorn import string with reload. There are no
unnecessary services, dependencies, models, or later-phase routes. Independent
acceptance verification still passes 7/7. No code was changed during this review.

Concrete gaps:

- `templates/base.html:4`: no viewport metadata. Mobile browsers can render the
  page using a desktop-sized layout viewport. Existing tests do not cover this.
- `app.py:9`: the old `TemplateResponse(name, context)` calling form emits a
  deprecation warning with the installed framework. Prefer the request-first
  form supported by the installed version.
- `app.py:5`: the relative template directory depends on the process working
  directory. An in-process request after changing to a temporary directory
  reproduced `TemplateNotFound`. The documented project-root launch works.
- Smaller polish: use a `main` landmark, identify the active navigation link,
  annotate the route return type, and add final newlines to all three files.
  These are quality improvements, not failed Phase 1 acceptance criteria.

## Telemetry review

The Pi session confirms 10 Mellum assistant requests, 9 tools (2 reads, 4 shell
commands, 3 writes), and normal restoration to DeepSeek. Files were written once
each; no edit/retry loop occurred. The two tool errors are the unsuccessful
`ls -la app.py` and `ls -la models.py` existence checks. The final shell command
ran the intended app tests successfully. No server command, compaction, or
tool-result trim appears in the session.

The worker summary's 49-second duration agrees with activation and completion
timestamps. The JSON run record reports 43 seconds because its duration uses
assistant-message timestamps at generation start and omits the final generation.
Similarly, `firstWriteSeconds: 17` identifies the start of the generation that
eventually emitted a write; the first write call was persisted at 23:31:40.999Z,
about 38 seconds after task generation began. It is not a measurement of a file
having been written after 17 seconds.

The reported 4,927 output tokens include substantial thinking content. Session
messages contain 16,051 characters in thinking blocks even though their separate
`reasoning` usage counters are zero. Do not interpret that zero as no reasoning.
Summed usage is 103,262 cache-read tokens and 10,355 cache-write tokens across
requests; the mode record drops the cache-write field and reports input zero.
Neither the cache-read sum nor the all-request token sum is the context size.
The final request's prompt was 14,606 tokens, well inside the 65,536-token window.

Remedy-specific attribution:

| Remedy | Observed behavior | What this establishes |
| --- | --- | --- |
| Name the layout | Read the tech-stack spec; wrote all three files at the specified paths | Consistent with the remedy, but the direct prompt also required this |
| Verify the spec | Ran the correct tests; kept existing tests unchanged; stopped at Phase 1 | Consistent with the remedy, but the direct prompt duplicated these instructions |
| Python developer role | Small, working Python implementation | No isolated evidence of benefit; quality gaps remained |
| Foreground server guard | No server start was attempted | No intervention or demonstrated benefit in this run |
| Trim tool output | Largest tool-result text was 3,687 characters, below its 8,000-character threshold | No trimming or demonstrated benefit in this run |

`guardBlocks: 0` and `nudges: 0` are passed as constants by this deployment's
worker, not measured per-remedy counters. `promptVersion: none` describes the
worker's own prompt and does not mean prompt remedies were disabled. The run
record has no immutable remedy configuration/hash snapshot or per-hook events.
Extension settings and prior hook regressions establish the configured behavior;
the session log does not capture the final provider-request prompt.

Both the failed search-loop trial and this successful trial had the same five
remedies. The changed direct prompt explicitly identified the empty starter,
required file creation, discouraged searching, and named the tech-stack read.
That clarification is the strongest candidate explanation for the improvement;
one pair of stochastic trials cannot establish causation or isolate any remedy.
To measure remedy benefit, repeat fresh-starter trials with the clarified prompt
fixed, compare all five remedies with none, then remove individual remedies.
Record correctness, scope violations, time to executed first write, tokens,
test changes, and actual guard/trim events.
