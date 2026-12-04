#!/usr/bin/env python3
"""Convert raw synthetic user JSON files into descriptive features.
No emission factors or annual predictions are embedded; join these features to
validated category-specific factors/models only after deciding allocation rules.
"""
import json, csv, glob, os
from collections import Counter, defaultdict
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))

def parse_dt(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))

def derive(profile):
    uid = profile["synthetic_user_id"]
    out = {"synthetic_user_id": uid, "city": profile["user_onboarding"].get("city"),
           "household_size": profile["user_onboarding"].get("household_size")}
    # Transport: sum observed GPS distances; mode-specific sums retain uncertainty.
    trips = profile.get("transport", {}).get("trip_records", [])
    out["observed_trip_count"] = len(trips)
    out["observed_gps_distance_km"] = round(sum(t.get("gps_distance_km", 0) for t in trips), 2)
    mode_dist = defaultdict(float)
    for t in trips:
        sig = t.get("mode_signal", {})
        mode_dist[sig.get("candidate", "unknown")] += t.get("gps_distance_km", 0)
    out["candidate_mode_distance_km_json"] = json.dumps({k:round(v,2) for k,v in mode_dist.items()}, sort_keys=True)
    out["mean_mode_confidence"] = (round(sum(t.get("mode_signal",{}).get("confidence",0) for t in trips)/len(trips),3) if trips else None)
    out["movement_observation_count"] = len(profile.get("transport",{}).get("movement_observations",[]))
    # Food: purchase quantities are grouped by food category and unit; don't imply consumed.
    items = profile.get("food",{}).get("grocery_line_items",[])
    qty_by_cat = defaultdict(float); count_by_cat = Counter()
    for x in items:
        cat=x.get("food_category","unclassified"); unit=x.get("unit","unknown")
        key=f"{cat}__{unit}"; qty_by_cat[key]+=float(x.get("quantity",0)); count_by_cat[cat]+=1
    out["grocery_line_item_count"] = len(items)
    out["grocery_quantity_by_category_unit_json"] = json.dumps({k:round(v,3) for k,v in qty_by_cat.items()},sort_keys=True)
    out["food_delivery_order_count"] = len(profile.get("food",{}).get("food_delivery_orders",[]))
    waste=profile.get("food",{}).get("food_waste_declaration")
    out["self_reported_food_waste_kg_week"] = waste.get("estimated_household_food_waste_kg_per_week") if waste else None
    # Energy: bill consumption and household gas are kept separate and unallocated.
    bills=profile.get("energy",{}).get("utility_bill_records",[])
    out["electricity_bill_period_count"] = len(bills)
    out["reported_household_electricity_kwh"] = round(sum(b.get("reported_consumption_kwh",0) for b in bills),2) if bills else None
    gas=profile.get("energy",{}).get("gas_records",[])
    out["gas_record_count"] = len(gas)
    out["gas_quantities_json"] = json.dumps([{"quantity":g.get("quantity"),"unit":g.get("unit")} for g in gas])
    screen=profile.get("energy",{}).get("screen_time_records",[])
    out["screen_time_observation_days"] = len(screen)
    out["mean_screen_time_minutes"] = round(sum(x.get("total_screen_time_minutes",0) for x in screen)/len(screen),1) if screen else None
    network=profile.get("energy",{}).get("network_usage_records",[])
    out["network_observation_periods"] = len(network)
    # Clothes: count kept and second-hand separately; returned items not counted as retained.
    clothing=[]
    for order in profile.get("clothes",{}).get("orders",[]):
        for item in order.get("items",[]): clothing.append(item)
    kept=[x for x in clothing if x.get("return_status")!="returned"]
    out["clothing_order_line_count"] = len(clothing)
    out["clothing_retained_quantity"] = sum(int(x.get("quantity",0)) for x in kept)
    out["clothing_second_hand_quantity"] = sum(int(x.get("quantity",0)) for x in kept if x.get("condition")=="second_hand")
    out["clothing_returned_line_count"] = sum(1 for x in clothing if x.get("return_status")=="returned")
    out["clothing_material_counts_json"] = json.dumps(dict(Counter(x.get("material","unknown") for x in kept)),sort_keys=True)
    # Availability flags ensure missing permissions are not silently converted to zero.
    out["gps_permission"] = profile["permissions"].get("gps_location")
    out["grocery_receipt_permission"] = profile["permissions"].get("grocery_receipt_extraction")
    out["wellbeing_permission"] = profile["permissions"].get("digital_wellbeing")
    return out

def main():
    rows=[]
    for path in sorted(glob.glob(os.path.join(BASE,"syn_user_*.json"))):
        with open(path,encoding="utf-8") as f: rows.append(derive(json.load(f)))
    if not rows:
        raise SystemExit("No syn_user_*.json files found.")
    target=os.path.join(BASE,"extracted_descriptive_features.csv")
    with open(target,"w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {target}")

if __name__=="__main__": main()
