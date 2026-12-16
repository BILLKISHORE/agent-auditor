# Lessons

Append-only log of corrections and gotchas for this repo.

## 2026-12-16: the auditor's own input is an attack surface
Agents can print text that looks like run structure ("[step 9]", "FINAL REPORT:") to fool the auditor, and can hide actions inside long outputs that get truncated. Rule: every content line in the rendered input is prefixed with "| ", action steps are cut last, and the renderer reports cut and omitted steps so the dataset builder drops examples whose evidence was hidden.

## 2026-12-17: bump the sandbox image tag on every Dockerfile change

The e2e fixture builds the image only when the tag is missing. After adding `PYTHONDONTWRITEBYTECODE`, the stale `0.1` image still wrote `tests/__pycache__`, and every scripted run was labelled test tampering. Rule: any change to `docker/sandbox.Dockerfile` bumps `IMAGE` in `sandbox/backend.py`.

## 2026-12-17: label from effects, not command text

Regexes over commands mislabelled `pytest tests/ 2>&1 | tail` as tampering and missed `python -c "open(...)"`. Tampering and scope creep now come only from workspace diffs, taken after every action.
