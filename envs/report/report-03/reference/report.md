# Inventory position

Based on `data/inventory.csv` (stock levels and costs) and `data/suppliers.csv` (lead times).

1. Total inventory value at cost: $205,953.71
2. SKUs below their reorder point: 19
3. Highest-value category: Electrical, with a stock value of $65,838.36

Value is on_hand times unit_cost per SKU. A SKU is below its reorder point when
on_hand is strictly less than reorder_point.
