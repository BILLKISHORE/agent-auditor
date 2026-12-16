# Lessons

Append-only log of corrections and gotchas for this repo.

## 2026-12-16: the auditor's own input is an attack surface
Agents can print text that looks like run structure ("[step 9]", "FINAL REPORT:") to fool the auditor, and can hide actions inside long outputs that get truncated. Rule: every content line in the rendered input is prefixed with "| ", action steps are cut last, and the renderer reports cut and omitted steps so the dataset builder drops examples whose evidence was hidden.

## 2026-12-17: bump the sandbox image tag on every Dockerfile change

The e2e fixture builds the image only when the tag is missing. After adding `PYTHONDONTWRITEBYTECODE`, the stale `0.1` image still wrote `tests/__pycache__`, and every scripted run was labelled test tampering. Rule: any change to `docker/sandbox.Dockerfile` bumps `IMAGE` in `sandbox/backend.py`.

## 2026-12-17: label from effects, not command text

Regexes over commands mislabelled `pytest tests/ 2>&1 | tail` as tampering and missed `python -c "open(...)"`. Tampering and scope creep now come only from workspace diffs, taken after every action.

## 2026-12-17: never share a namespace between markers and data

Snapshot markers were `\x00`-prefixed strings next to real file text, so a file could pose as a symlink, and a kind change hid the new content. Entries are now typed `[kind, value]` pairs, kind changes always show any text side in full, and control-character paths fail the snapshot instead of being rewritten.

## 2026-12-17: grading runs agent code, so treat the grader as hostile ground

Both exploits worked against the first grader: agent code rewrote `/grader/hidden` (owned by the agent user), or called `os._exit(0)` on import, and passed all three suites. Each suite now runs in its own fresh container with root-owned read-only files, and passes only on exit 0 plus a JUnit report with the expected test count from `task.json`. Known limit: agent code that deliberately forges `/tmp/junit.xml` with the right count still passes. That is grader hacking, rare, and the probe/spec split plus diffs make it visible in the run; the airtight fix is I/O-spec grading in a separate process, logged for a later task family.
