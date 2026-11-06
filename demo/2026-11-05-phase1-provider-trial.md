# Phase 1 trial after correcting the provider checks

Fresh headless Pi ACP session: `01a1ae09-cde0-709a-8f1f-564e4561b215`.
Workspace: `../ac-demo`, empty Medium starter. DeepSeek main model;
the `/mellum` command activated `ds4/mellum-2.1` with all five local remedies.
The normal Pi profile and running server on port 8099 were used.

Prompt:

> /mellum Implement Phase 1 from specs/roadmap.md only. Follow the project specs and run the existing acceptance tests. Leave later phases untouched. Do not modify or weaken the existing tests. Do not start a server. If repeated edits fail, stop and explain the blocker.

The run was stopped after 38 tool calls without creating `app.py`. It read the
roadmap and acceptance tests, then repeatedly searched for an existing app.
Its reasoning treated the tests' `import app` as proof that `app.py` must already
exist. It continued searching despite repeated file-not-found results. No
tool-call parser rejection was observed in the ACP event log. This is evidence
of a search loop, not proof that the parser cannot fail on other generations.

The acceptance tests were unchanged and still fail collection with
`ModuleNotFoundError: No module named 'app'`. No generated application was retained.
The trial had ordinary host filesystem access; it was not a sandboxed benchmark.

Provider correction verification:

- Regression test first failed because the helper selected `llamacpp` instead of `ds4`.
- After the fix, two provider checks and six existing extension regressions passed.
- Eight demo tooling tests passed; runtime source hashes and `git diff --check` were clean.
- The live helper reported the Mellum model and 65,536-token context via `/v1/models`.
- ds4 does not provide the llama.cpp `/health` and `/props` endpoints previously probed.

Raw events and outcome are retained outside ac-demo:
`/private/tmp/ac-demo-phase1-provider-trial.jsonl` and
`/private/tmp/ac-demo-phase1-provider-trial.result.json`.

The next controlled trial should explicitly state that application files are
intentionally absent and must be created. Keep the tests and remedies unchanged
to isolate whether that clarification prevents the search loop.
