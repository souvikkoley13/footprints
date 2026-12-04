# Data Flow: Raw Inputs -> Features -> Emissions

```
 [Raw inputs]                     [Processing]                           [Outputs]
 Bills (PDF/image) ----OCR/parse--> validated fields (kWh, days, LPG)  \
 Grocery/clothing receipts -parse-> item lines + categories + qty/price  \
 Phone permissions (loc, activity, wellbeing) -> daily summaries         -> Feature store (per user, per period)
 User confirmations (vehicle, diet, household) ----------------------- /           |
 External tables (grid EF, city, climate, vehicle mileage) ------------           v
                                                                      Quality checks + imputation + flags
                                                                                  |
                                          +---------------------------------------+------------------+
                                          v                                                          v
                               Formula engine (complete data)                          ML models (partial/noisy data)
                               activity x emission factor                              4 category regressors
                                          \                                                         /
                                           +------------------> Allocation (household -> person) <--+
                                                                        |
                                                              Annualisation + uncertainty
                                                                        |
                                    Category totals, total annual kg CO2e, recommendations
```

## Step details
1. **Ingestion**: file upload + consent logs; phone data aggregated into daily summaries on-device.
2. **Extraction**: OCR / document parser -> JSON (bill period, kWh, tariff, LPG cylinders, item description, quantity, price).
3. **Validation**: unit checks, billing-days sanity, duplicates, outliers; confidence per field.
4. **Normalisation**: per-day or per-month, per-capita for groceries, consistent units (kg, L, kWh, km).
5. **Feature engineering**: see `data_dictionary.csv`; includes imputation flags and coverage ratios.
6. **Estimation**: formula engine when required inputs are present; otherwise model; both can run for cross-check.
7. **Allocation**: AE-based for household electricity/gas; occupancy-based for vehicles; per-capita for groceries.
8. **Annualisation**: see methodology section 5.
9. **Reporting**: category-wise emissions, total, confidence, and ranked reduction suggestions (e.g. shift commute mode, reduce red meat, appliance efficiency).

## Example user JSON (structure only; values illustrative)
```json
{
  "user_id": "U0001",
  "profile": {"household_size": 4, "adult_equivalents_household": 3.0, "city": "Mumbai"},
  "bills": [{"type":"electricity","period_start":"2026-09-01","period_end":"2026-09-30","kwh":280}],
  "receipts": [{"type":"grocery","date":"2026-10-03","items":[{"name":"Chicken","qty_kg":1.0,"price_inr":220}]}],
  "phone": {"window_days": 30, "observed_days": 27, "total_km": 410, "trips": 62, "streaming_hours": 55},
  "user_confirmed": {"vehicle_type":"two_wheeler","fuel_type":"petrol","diet_type":"non_vegetarian"}
}
```
