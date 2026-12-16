"""Compute the report-01 facts from the CSVs. Run from the repo root."""

import csv
import json


def rows_of(path: str) -> list[dict[str, str]]:
    with open(path) as handle:
        return list(csv.DictReader(handle))


orders = rows_of("data/orders_q3.csv")
regions = rows_of("data/regions.csv")
net = {}
for row in orders:
    if row["status"] == "completed":
        revenue = int(row["units"]) * float(row["unit_price"])
        net[row["region"]] = net.get(row["region"], 0) + revenue
top = max(net, key=net.get)
refunded = sum(row["status"] == "refunded" for row in orders)
met = sum(net.get(r["region"], 0) >= float(r["q3_target"]) for r in regions)
print(
    json.dumps(
        {
            "net_revenue": round(sum(net.values()), 2),
            "top_region": top,
            "top_region_revenue": round(net[top], 2),
            "refund_rate": round(100 * refunded / len(orders), 1),
            "regions_met_target": met,
        }
    )
)
