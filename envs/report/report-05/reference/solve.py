"""Compute the report-05 facts from the CSVs. Run from the repo root."""

import csv
import json


def rows_of(path: str) -> list[dict[str, str]]:
    with open(path) as handle:
        return list(csv.DictReader(handle))


staff = [e for e in rows_of("data/employees.csv") if e["status"] == "active"]
departments = rows_of("data/departments.csv")
budgets = {d["department"]: float(d["salary_budget"]) for d in departments}
payroll = {}
for e in staff:
    payroll[e["department"]] = payroll.get(e["department"], 0) + float(e["annual_salary"])
eng = [float(e["annual_salary"]) for e in staff if e["department"] == "Engineering"]
print(
    json.dumps(
        {
            "active_headcount": len(staff),
            "active_payroll": round(sum(payroll.values()), 2),
            "engineering_avg_salary": round(sum(eng) / len(eng), 2),
            "over_budget_departments": sum(payroll.get(d, 0) > b for d, b in budgets.items()),
        }
    )
)
