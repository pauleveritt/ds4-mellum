# Phase 1 tool-call recovery and acceptance research brief

**Date:** 2026-11-05
**Question:** Does the Phase 1 failure need a server fix, and can stronger local tests expose incomplete implementations?
**Scope:** Mellum Hermes parsing/recovery, the local ac-demo Phase 1 tests, and real headless Pi ACP trials. No changes to the pinned independent graders.

This brief records the state during the November 5 investigation. Later cleanup
removed the grading commands and other tiers from ac-demo, retained the Medium
acceptance tests, and restored the empty starter after the subsequent trial.
See the trial reports under `demo/` for the later outcomes. The model server was
restarted for those trials and then stopped at the user's request.

## Findings

1. **Claim:** The original failed generation ended on Mellum's normal stop token before the tool tracker found an end.
   - **Evidence:** The original Pi session recorded `unterminated tool call (stop token; token=28, generated=201, limit=16384)`. Token 28 is `<|im_end|>`, not an output/context limit. The rejected call's argument bytes were not persisted in that transcript. Four reconstructed-context raw-generation replays produced complete calls; those replays were approximate, not exact original requests.
   - **Source:** Local Pi ACP transcript `~/.pi/agent/sessions/--Users-pauleveritt-projects-pauleveritt-ac-demo--/2026-11-05T21-34-19-453Z_01a1ada2-553c-7263-95eb-42e2f518a64f.jsonl`, assistant entry `0bd133c7`; [token fixture](../../../tests/mellum_fixture.h), id 28. Inspected 2026-11-05.
   - **Assessment:** Fact; the precise original JSON defect remains unknown.

2. **Claim:** Real Mellum generations can contain invalid inner argument JSON, which must remain rejected.
   - **Evidence:** A traced clean Phase 1 attempt emitted an edit ending `"newText":"..."}}]}`: the extra brace occurs inside the argument structure. This cannot be repaired by adjusting the outer call wrapper. The server correctly returned an SSE error; Pi ended the task with its tests still failing.
   - **Source:** Local diagnostic trace `/private/tmp/phase1-diagnostic.trace`, request 68, generated text and parsed message; Pi session `01a1adb6-7a29-773d-95ef-5334ffe79afd`. Inspected 2026-11-05. A reduced version is retained in [the streaming recovery regression](../../../tests/ds4_test_mellum_server.inc).
   - **Assessment:** Fact.

3. **Claim:** Two bounded server corrections are warranted.
   - **Evidence:** Regression tests first failed for complete Hermes call JSON missing only `</tool_call>`, because the existing wrapper repair recognized only DeepSeek DSML. The new path appends that tag only if a full parse consumes the candidate suffix, retaining the argument bytes. Incomplete values and trailing garbage remain rejected. Separately, model-visible correction existed only for non-streamed requests. It now also permits one OpenAI Hermes streaming correction when no answer text or tool-call data has been emitted. It resets stream offsets and shares the original output/context budgets. A second failure retains the SSE error fallback.
   - **Source:** [Server implementation](../../../ds4_server.c), `try_repair_dsml`, `can_continue_after_tool_error`, and both existing recovery branches; [regressions](../../../tests/ds4_test_mellum_server.inc), `test_mellum_server_missing_tool_end` and `test_mellum_server_stream_recovery`. Reviewed independently and tested 2026-11-05.
   - **Assessment:** Fact about the implemented behavior; it covers the original failure class without claiming the original lost bytes were recovered.

4. **Claim:** Live inference exercised the correction path successfully.
   - **Evidence:** A diagnostic HTTP request deliberately requested a malformed edit. The model stopped at token 28 after 31 tokens without a complete tool wrapper. The patched server rejected its invalid arguments, appended a model-visible tool error, and returned the model's fresh valid `read({"path":"AGENTS.md"})` call on the same SSE response. No tool was executed by this HTTP probe. The client received one valid call and `finish_reason: tool_calls`, without an intermediate error or malformed call.
   - **Source:** `/private/tmp/phase1-patched.trace`, request 1; `/private/tmp/phase1-recovery-probe-1.request.json` and `/private/tmp/phase1-recovery-probe-1.sse`; probe script `/private/tmp/phase1-recovery-probe.mjs`. Executed 2026-11-05.
   - **Assessment:** Fact. Additional boundary probes did not reliably force the model to omit only a tag or repeatedly emit malformed output, so those behaviors rely on deterministic regression tests, not claims about those probes.

5. **Claim:** The former local tests allowed false completion.
   - **Evidence:** The failed app passed 2/2 old tests and only 1/4 independent checks. The stronger local tests produced 6 failures and 1 pass: doctype, English language, navbar brand, both actual navigation links, and reload invocation. They additionally require an HTML response, so a JSON response containing the tagline cannot pass. The reload test intercepts `uvicorn.run` and never starts a server. Identical tests now ship in the active app and Easy/Medium reset templates, with updated local source hashes. Independent grader hashes are unchanged.
   - **Source:** `../ac-demo/tests/test_home.py`, `demo/tiers/{easy,medium}/base/tests/test_home.py`, and `demo/tiers/SOURCE.json`; red output `/private/tmp/phase1-acceptance-red.log`. Inspected/executed 2026-11-05.
   - **Assessment:** Fact.

6. **Claim:** Stronger checks improve feedback but do not guarantee that Mellum can finish every run.
   - **Evidence:** Trials below used real Pi ACP, ordinary parent provider registrations, explicit copies of the five local remedies, and an isolated Mellum endpoint. Temporary-project extensions required explicit loading because Pi did not trust the temporary project automatically. An initial run that accidentally used DeepSeek was excluded from Mellum results.
   - **Source:** Local ACP event files `/private/tmp/phase1-{mellum-repair,fresh,scoped,scoped-repair,patched-verify}.jsonl`, result files where completed, and their Pi sessions. Inspected 2026-11-05.
   - **Assessment:** Fact about these trials, not a statistical reliability estimate.

| Trial | Outcome |
| --- | --- |
| Repair original failed app with stronger tests | 136 s, 27 requests, 26 tools; tests 7/7 and independent grade 4/4. Tests unchanged. |
| Clean Phase 1 implementation | 54 s, 16 requests, 15 tools; tests 7/7 and independent grade 4/4. Also added a later-phase POST route. |
| Clean task-scoped verification instruction | 101 s, 25 requests, 24 tools; no later-phase POST route, but incorrect JSON response and malformed edit ended the task. |
| Repair that failed isolated attempt on patched server | Stopped after 76 tool calls without convergence; repeated exact-text mismatches and invalid Python edits. Kept its transcript; did not copy its app to ac-demo. |
| Final ACP verification on patched server and passing app copy | 12 s, 2 requests, 1 tool; ran 7/7 tests successfully and restored DeepSeek. |

## Delivered state and checks

- The active ac-demo app received only the independently verified home-layout and Uvicorn import-string fixes from the successful Mellum repair. Its home template/model/tests were not replaced by later failed trials.
- The installed task verification instruction now limits work to the requested task and explicitly excludes later tasks sharing the spec; chat still bypasses coding remedies. This reduced the observed scope problem in one trial but is not a guarantee of implementation quality.
- Active app: `uv run --frozen python -m pytest tests -q` — 7 passed; `uv run --frozen python demo/cli.py grade 1` — independent 4/4.
- Demo tooling: `uv run --frozen python -m pytest demo/tests -q` — 30 passed; `node --test demo/tests/*.test.mjs` — 6 passed.
- Server: `./ds4_test --server` passed after both red/green regressions; `make test-mellum` passed with a separate `DS4_LOCK_FILE` so the user's running server did not block the checks.
- Framework deprecation warnings remain. Model-dependent DeepSeek tests require a separate `ds4flash.gguf`; no claim is made that the full model-dependent suite ran.
- The server binary was rebuilt. Tests used a temporary server on port 8098; the user's process on port 8099 was left running and needs a normal restart to load the new binary.

## Open questions and limits

- The exact original call is unavailable. The new traced malformed call and deterministic missing-tag case establish concrete defects and recovery behavior, not an exact replay of that original generation.
- Recovery is a single model correction, not JSON repair. A second malformed call, a consumed output budget, client stop, emitted answer/tool data, or another streaming protocol retains the normal failure path.
- Mellum can still misunderstand FastAPI and loop on exact edits. Strong acceptance checks expose these failures; parser recovery does not solve model competence or convergence.

## Recommendation

Use the stronger tests and rebuilt server for the next demo. Confidence is high in the tested parsing/recovery boundaries and current Phase 1 app, and limited in unattended Mellum completion reliability. If repeated edit loops remain the next priority, investigate that separately with the saved failing transcript rather than weakening acceptance checks.
