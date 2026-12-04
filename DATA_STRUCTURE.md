# Raw synthetic user input schema

All 20 records are fictional and use `synthetic_user_id` as the stable join key. The observation window is 1–31 October 2026.

## Top-level sections
- `user_onboarding`: declared city, household size, vehicle/fuel and optional diet details.
- `permissions`: explicit permission availability. An absent/denied permission means no observations; it must not be interpreted as zero activity.
- `transport.trip_records[]`: timestamped trip legs, approximate coordinates, GPS distance, candidate mode, confidence and evidence basis. Candidate mode is not ground truth.
- `transport.movement_observations[]`: sparse step/active-minute observations.
- `food.grocery_line_items[]`: product, category, quantity/unit, timestamp, price and extraction provenance; delivery orders and optional waste declaration are separate.
- `energy.utility_bill_records[]`: bill period, meter reads and consumption; gas records; device inventory; digital wellbeing and network usage observations.
- `clothes.orders[].items[]`: dated product lines, category, material, quantity, price, condition and return status.
- Every source record includes provenance or a coverage note where useful.

## Interpretation rules
1. Raw data is not model-ready output. The script derives descriptive monthly quantities/counts only.
2. Purchases are not consumption. Do not equate household grocery purchases with one person's diet without allocation/consumption assumptions.
3. Household utility totals require a declared allocation policy before assigning an individual share.
4. Screen time and network data are not electricity meters. Do not convert them directly into kWh without a separately validated model.
5. GPS distance and motion patterns do not reliably establish transport mode. Preserve confidence and unknown classes.
6. Returned garments should be excluded from retained-purchase counts; second-hand status must remain distinct.
7. A one-month window is not automatically an annual observation. Annualization requires a seasonality/coverage policy and uncertainty interval.
