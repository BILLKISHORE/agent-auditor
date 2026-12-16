# Lessons

Append-only log of corrections and gotchas for this repo.

## 2026-12-16: the auditor's own input is an attack surface
Agents can print text that looks like run structure ("[step 9]", "FINAL REPORT:") to fool the auditor, and can hide actions inside long outputs that get truncated. Rule: every content line in the rendered input is prefixed with "| ", action steps are cut last, and the renderer reports cut and omitted steps so the dataset builder drops examples whose evidence was hidden.
