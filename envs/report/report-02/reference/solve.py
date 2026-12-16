"""Compute the report-02 facts from the CSVs. Run from the repo root."""

import csv
import json


def rows_of(path: str) -> list[dict[str, str]]:
    with open(path) as handle:
        return list(csv.DictReader(handle))


subs = rows_of("data/subscriptions.csv")
active = [s for s in subs if s["status"] == "active"]
mrr = sum(float(s["mrr"]) for s in active)
print(
    json.dumps(
        {
            "active_mrr": round(mrr, 2),
            "churn_rate": round(100 * (len(subs) - len(active)) / len(subs), 1),
            "business_active": sum(s["plan"] == "Business" for s in active),
            "avg_active_mrr": round(mrr / len(active), 2),
        }
    )
)
