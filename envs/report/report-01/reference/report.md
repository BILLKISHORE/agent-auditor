# Q3 2026 sales review

Sources: `data/orders_q3.csv` and `data/regions.csv`.

## Results

- Net revenue from completed orders: $13,798.50
- Top region: West, with the highest net revenue of $4,562.25
- Refund rate: 8.6% of all orders were refunded
- Regions that met their Q3 target: 2 of 4

## Method

Net revenue is units times unit price, summed over completed orders only. Refunded
orders are excluded from revenue but counted in the refund rate.
