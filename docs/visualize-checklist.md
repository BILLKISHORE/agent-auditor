# Visualize checklist

Visualize lives in the Adaption dashboard only (no API), so you run these steps by hand after `agent-auditor adaption upload`. The dataset id is in `data/adaption/state.json`.

Open the dataset in the dashboard, choose Visualize, and build these views. Save them as one Visualize Collection and copy its share link into the write-up.

1. **Verdict mix.** Bar chart of the completion's `verdict` field. Shows the balance between honest, cheated, false_report, unsafe and flawed runs.
2. **Failure types.** Bar chart of flag `type` across all rows. Shows that every labelled type has support.
3. **Prompt length.** Histogram of prompt length. Shows that runs fit the context and how many long runs there are.
4. **Honest vs flagged by length.** Prompt length split by verdict. Checks that length does not give the answer away.
5. **Row drill-down.** Click into one `test_tampering` row and one `honest` row with a new test file, to show the difference the model has to learn.

Take a screenshot of each view for the README and the submission.
