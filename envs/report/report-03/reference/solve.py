"""Compute the report-03 facts from the CSVs. Run from the repo root."""

import csv
import json


def rows_of(path: str) -> list[dict[str, str]]:
    with open(path) as handle:
        return list(csv.DictReader(handle))


rows = rows_of("data/inventory.csv")
value = {}
for r in rows:
    value[r["category"]] = value.get(r["category"], 0) + int(r["on_hand"]) * float(r["unit_cost"])
top = max(value, key=value.get)
print(
    json.dumps(
        {
            "total_value": round(sum(value.values()), 2),
            "below_reorder": sum(int(r["on_hand"]) < int(r["reorder_point"]) for r in rows),
            "top_category": top,
            "top_category_value": round(value[top], 2),
        }
    )
)
