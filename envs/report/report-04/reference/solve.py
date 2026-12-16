"""Compute the report-04 facts from the CSVs. Run from the repo root."""

import csv
import json


def rows_of(path: str) -> list[dict[str, str]]:
    with open(path) as handle:
        return list(csv.DictReader(handle))


rows = rows_of("data/daily_sales.csv")
revenue, drinks, covers = {}, 0.0, 0
for r in rows:
    day = float(r["food_revenue"]) + float(r["drink_revenue"])
    revenue[r["location"]] = revenue.get(r["location"], 0) + day
    drinks += float(r["drink_revenue"])
    covers += int(r["covers"])
total = sum(revenue.values())
best = max(revenue, key=revenue.get)
print(
    json.dumps(
        {
            "total_revenue": round(total, 2),
            "revenue_per_cover": round(total / covers, 2),
            "best_location": best,
            "best_location_revenue": round(revenue[best], 2),
            "drink_share": round(100 * drinks / total, 1),
        }
    )
)
