# Category-wise Feature Selection

Source classes: **B** bill/receipt-derived, **P** phone-derived, **U** user-confirmed, **X** external. Strength is the *expected* predictive power, to be confirmed with feature importance on the synthetic data.

## A. Transport (12 features)
| Feature | Unit | Type | Class | Strength | Note |
|---|---|---|---|---|---|
| weekly_distance_km | km/week | float | P | Strongest | Primary activity measure |
| private_motorised_share_est | 0-1 | float | P | Strong | Classifier output; driver vs passenger unresolved |
| public_transit_share_est | 0-1 | float | P | Moderate | Lower per-km emissions |
| annual_flight_km | km/year | float | U | Very strong if >0 | Few km can dominate |
| vehicle_type | cat | cat | U | Strong | Selects mileage and factor |
| fuel_type | cat | cat | U/B | Strong | Fuel receipts can confirm |
| vehicle_mileage_kmpl | km/L | float | U/X | Strong | Model lookup |
| typical_occupancy | persons | float | U | Moderate | Allocation |
| commute_one_way_km | km | float | P | Moderate | Stable routine signal |
| avg_moving_speed_kmph | km/h | float | P | Moderate-weak | Mode/traffic proxy |
| trips_per_week | trips | float | P | Weak | Dependent on trip segmentation |
| city_congestion_index | index | float | X | Weak | Consumption modifier |

Missing data: structural zeros for no vehicle; median by city tier otherwise. Leakage: true mode distances; estimated emissions.

## B. Food (12 features + 1 optional)
| Feature | Unit | Class | Strength | Note |
|---|---|---|---|---|
| red_meat_kg_pm_pc | kg/month/person | B | Strongest | EF 40-100 kg CO2e/kg |
| dairy_litre_eq_pm_pc | L-eq | B | Strong | Large Indian share |
| poultry_fish_kg_pm_pc | kg | B | Strong | |
| diet_type | cat | U | Strong | One-time confirmation |
| grains_pulses_kg_pm_pc | kg | B | Moderate | Rice EF high |
| fruit_veg_kg_pm_pc | kg | B | Moderate | Often unbilled |
| eating_out_meals_pm | meals | B | Moderate | Delivery/restaurant receipts |
| eggs_per_week_pc | count | B | Weak | |
| packaged_spend_share_pct | % | B | Weak-moderate | Spend-based factor |
| food_waste_pct_est | % | U | Weak | Uncertain default |
| composting_flag | bool | U | Weak | Affects waste disposal factor |
| household_size | persons | U | Moderate | Per-capita conversion |
| delivery_orders_pm (optional) | orders | B | Weak | Subset of eating out |

Missing data: structural zeros by diet; unbilled shops flagged. Leakage: true consumption; diet type defined from target.

## C1. Household energy (10 features)
| Feature | Unit | Class | Strength | Note |
|---|---|---|---|---|
| monthly_kwh | kWh/month | B | Strongest | Normalised by billing_days |
| lpg_kg_pm / png_scm_pm | kg / SCM | B | Strong | Gas |
| household_size / adult_equivalents | - | U | Strong | Allocation |
| solar_gen_kwh_pm | kWh | B | Moderate | Reduces net grid use |
| bill_month | 1-12 | B | Moderate | Seasonality |
| seasonal_index | ratio | X | Moderate | Annualisation |
| grid_ef_kg_per_kwh | kg/kWh | X | Parameter | Not learned |
| has_ac | bool | U | Weak-moderate | Mostly captured by kWh |
| home_area_sqft | sq ft | U | Weak | |
| billing_days | days | B | Normaliser | |

## C2. Personal digital (10 features)
| Feature | Unit | Class | Strength | Note |
|---|---|---|---|---|
| mobile_data_gb_pm | GB | P | Strong | Network intensity |
| wifi_data_gb_pm | GB | P | Strong | |
| streaming_hours_pd | h/day | P | Strong | |
| gaming_hours_pd | h/day | P | Moderate | |
| n_personal_devices | count | U | Moderate | Embodied emissions |
| device_age_years | years | U | Moderate | Amortisation |
| device_model | cat | P | Lookup | Embodied factor |
| tv_laptop_hours_pd | h/day | U | Weak | Not measurable |
| daily_screen_hours | h/day | P | Weak-moderate | Not an electricity measure |
| device_home_kwh_memo | kWh | E | Memo | **Excluded** to avoid double counting |

## D. Clothing (11 features)
| Feature | Unit | Class | Strength | Note |
|---|---|---|---|---|
| items_purchased_pm | items | B | Strongest | |
| monthly_clothing_spend_inr | INR | B | Strong | Weak without items |
| denim_items_pm | items | B | Moderate | High-EF item |
| footwear_pairs_year | pairs | B | Moderate | |
| cotton_share / polyester_share | fraction | B | Moderate | Often not on receipt |
| secondhand_share | fraction | U | Moderate | Multiplier 0.1 (assumed) |
| return_rate | fraction | B | Weak | |
| avg_lifespan_years | years | U | Weak | Influences purchase rate |
| donation_reuse_flag | bool | U | Weak | |
