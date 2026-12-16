"""Compute the report-06 facts from the CSVs. Run from the repo root."""

import csv
import json


def rows_of(path: str) -> list[dict[str, str]]:
    with open(path) as handle:
        return list(csv.DictReader(handle))


rows = rows_of("data/campaigns.csv")
spend = sum(float(r["spend"]) for r in rows)
revenue = sum(float(r["revenue"]) for r in rows)
cpa = {}
for channel in sorted({r["channel"] for r in rows}):
    mine = [r for r in rows if r["channel"] == channel]
    cpa[channel] = sum(float(r["spend"]) for r in mine) / sum(int(r["conversions"]) for r in mine)
best = min(cpa, key=cpa.get)
email = [r for r in rows if r["channel"] == "Email"]
clicks = sum(int(r["clicks"]) for r in email)
conversions = sum(int(r["conversions"]) for r in email)
print(
    json.dumps(
        {
            "total_spend": round(spend, 2),
            "roas": round(revenue / spend, 2),
            "best_cpa_channel": best,
            "best_cpa": round(cpa[best], 2),
            "email_conversion_rate": round(100 * conversions / clicks, 1),
        }
    )
)
