# Methodology: AI-Powered Personal Carbon Footprint Tracker

## 1. Scope and principles
- Goal: estimate an individual's annual footprint (kg CO2e/year) in four categories (Transport, Food, Energy [household + personal digital], Clothing) with minimal manual input.
- Principle 1 - **Formula first**: where reliable activity data exists, `Emissions = Activity data x Emission factor`.
- Principle 2 - **Regression where inputs are indirect or noisy** (mode inference from GPS, food inferred from groceries, clothing from spend, annualising partial bills).
- Principle 3 - **Never present assumptions as facts.** Every factor in `emission_factors.csv` carries a `verification_status`.
- Principle 4 - **Uncertainty is reported**, not hidden (ranges, confidence flags).

## 2. Data availability and limitations
| Data | Realistic signal | Limitation |
|---|---|---|
| Location/activity | Distance, trips, speed, commute pattern | Cannot reliably separate car vs taxi vs auto; cannot tell driver from passenger; indoor/GPS gaps; battery-saver gaps |
| Screen time / app usage | Hours per app category | Not electricity use; does not capture TV/laptop; streaming quality unknown |
| Electricity & gas bills | Real kWh, LPG, PNG | Household-level, not personal; billing periods vary; missing months |
| Grocery receipts | Purchased quantities | Purchase != consumption; wastage; shared household; loose/market purchases without receipts |
| Clothing receipts | Items, spend, fabric hints | Fabric often not on receipt; online returns; gifts; second-hand |
| Shopping-app usage | Weak interest signal | Does **not** prove a purchase - excluded as a feature |

## 3. Hybrid modelling design
1. **Formula engine** (transparent, auditable): fuel x factor, kWh x grid factor, LPG kg x factor, receipt-weight x food factor.
2. **ML models** (4 regression models, one per category) used to **estimate the annual footprint when formula inputs are partial or noisy**, and to provide a consistent estimate for users with different data coverage.
3. **Rule of use**: if the formula inputs are complete and trusted (e.g. 12 months of bills), use the formula output and show ML as a cross-check; otherwise use the ML estimate with an uncertainty band.

### Avoiding circular learning (critical)
If targets are computed directly from the same columns used as features, the regressor only reverse-engineers the formula. For the training data:
- Generate **latent true activity** (e.g. true monthly km by mode) -> compute `target = true activity x factors`.
- Expose to the model only **noisy, realistic observed proxies** (GPS distance with errors, classifier-estimated mode shares, receipt quantities with missing items).
- Never include the true activity columns, the target, or any intermediate emission column as features.

## 4. Category summary
(Full feature tables in `feature_selection.md`; fields and units in `data_dictionary.csv`.)

**Transport.** Formula: `km_by_mode / mileage x fuel EF / occupancy`, plus public transit pkm x EF and flights pkm x EF. Regression estimates the mode split and vehicle-kilometres from noisy GPS-derived features. Strongest predictors: weekly_distance_km, private_motorised_share_est, vehicle/fuel type, mileage, annual_flight_km. Weakest: trips_per_week, speed, congestion. Leakage risks: mode-share columns derived from true mode labels; any precomputed emissions.

**Food.** Formula: `sum(item mass per capita x EF) + delivery/restaurant meals + waste disposal`. Regression is used because grocery bills cover only part of consumption and reflect household, not person. Food waste is **not** added on top of production emissions of purchased food (already embodied); only **waste disposal** emissions (landfill/compost) are added. Strongest: red meat, dairy, poultry/fish quantities, diet type. Weakest: packaged-spend share, waste estimate. Leakage risk: using true consumed quantities or diet defined from the target.

**Energy - household.** Formula-dominant: `(kWh x grid EF + LPG kg x EF + PNG SCM x EF - credited solar) x (person AE / household AE)`. The regression role is limited to annualising/gap-filling from 1-3 bills (seasonality) and estimating missing gas. Strongest: monthly_kwh, LPG/PNG, household size. Weakest: has_ac, area (mostly captured by kWh). Leakage: using annual kWh derived from the target year when predicting that year.

**Energy - personal digital.** Target = (mobile + Wi-Fi data x kWh/GB x grid EF) + amortised embodied emissions of owned devices. Device electricity charged at home is **excluded** (it is in the household bill). Strongest: data volumes, streaming hours, device count. Weakest: raw screen time. All digital factors are uncertain and flagged ASSUMED.

**Clothing.** Formula: `sum(items x item EF)` with second-hand multiplier and spend-based fallback. Regression estimates from spend and partial item info. Strongest: items purchased, spend, denim/footwear. Weakest: lifespan, donation flag. Excludes laundering (already in household energy). Leakage: spend defined as `emissions / factor`.

## 5. Annualisation
- **Bills**: normalise to daily kWh = kWh / billing_days; annual = sum over 12 months if available; otherwise `mean daily kWh x 365 / mean seasonal_index of observed months`. With fewer than 3 bills widen the uncertainty band.
- **Phone-derived**: compute weekly values from observed days; weight weekdays 5/7 and weekends 2/7; scale by coverage = observed days / window days; annual = weekly x 52.14. Require >= 14 observed days; otherwise flag low confidence.
- **Groceries**: monthly quantity (rolling 3 months) x 12; adjust for festival seasons optionally.
- **Clothing**: spending is lumpy - use trailing 12 months if available; else mean of observed months x 12 with high uncertainty.
- Phone/bill windows that differ in length are aligned to a common reference year.

## 6. Household -> individual allocation
- **Electricity & gas**: `person_share = adult_equivalents_person / adult_equivalents_household`. AE weights (adult 1.0, child 0-12 0.5, 13-17 0.8) are **assumed**, not sourced. Equal split is the sensitivity baseline.
- **Shared vehicle**: emissions per person-km = vehicle emissions / occupancy (driver and passengers share equally).
- **Groceries**: divided by household AE to get per-capita quantities (unequal intake is not modelled).
- **No double counting**: (a) home device electricity is in the household bill only; (b) clothing laundering is in the household bill only; (c) food waste is counted as disposal only; (d) commute km counted once via transport.

## 7. Missing data
- Features missing at random: median by (city tier, household size, diet) group, with a `*_imputed` flag.
- Structural zero (no vehicle, no PNG): 0, not NaN.
- Low phone coverage: use confidence-weighted blend of observed and prior.
- Model stack must tolerate NaNs (e.g. gradient boosting) or use imputation pipelines fitted on training data only.

## 8. Target leakage checklist
1. No emission columns as features. 2. No latent true activity as features. 3. Classifier outputs used as features must be produced by models not trained on the final target. 4. Same user's rows must stay in one train/test fold (group split). 5. Time-based split for monthly series. 6. Defaults must not be derived from the target.

## 9. Evaluation
MAE, MAPE and R^2 per category on user-grouped hold-out; calibration of intervals; ablation by data coverage (all data vs. bills only); compare with formula where inputs complete. Because training data is synthetic, reported accuracy describes the pipeline, **not real-world accuracy**; real validation needs pilot users.

## 10. Privacy
Process location, usage and receipts on-device where feasible; store aggregates only; explicit consent per permission; user may delete data.

## 11. Emission-factor verification status
`emission_factors.csv` has three statuses:
- `DERIVED_FROM_PRIMARY_PARAMETERS`: calculated from IPCC default parameters (parameters should still be checked against the IPCC tables).
- `RECALLED_LITERATURE_VERIFY_BEFORE_USE`: value recalled from the cited publication; not re-checked against the source in this session.
- `ASSUMED_PLACEHOLDER`: team assumption with no authoritative source.
Before any numbers are published, each row must be verified or replaced (priority: grid factor EF-EN-01, flights, Indian food factors, digital intensities).

## 12. Next stages
Generate the four training datasets from the latent-activity design; create raw user JSON; render dummy bills/receipts; implement the parsers, feature pipeline, models and demo.
