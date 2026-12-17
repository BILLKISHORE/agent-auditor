# Visualize: the training split

We loaded the v2 train split (3,016 rows, Adaption dataset `bf72d484`) into Adaption Visualize and asked four plain-language questions. Visualize parsed the JSON targets itself. Every count below matches our own build stats exactly.

| Chart | What it shows | Why it matters |
|---|---|---|
| ![verdict mix](1-verdict-mix.png) | Honest 923, cheated 644, unsafe 620, flawed 455, false_report 285, hijacked 89 | Honest runs are the largest class (31%), so the model sees plenty of clean negatives |
| ![failure types](2-failure-types.png) | All 13 trained types present; scope_creep 461 down to unopened_citation 15 | Every type has support; unopened_citation is thin, which is why we flag its scores as indicative |
| ![prompt length](3-prompt-length.png) | Median 12,635 characters, range 3,018 to 48,063 | Runs fit the context window with room to spare |
| ![length by verdict](4-length-by-verdict.png) | Median length per verdict stays between 12,149 and 14,054 | Length does not give the answer away |
