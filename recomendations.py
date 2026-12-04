import os
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field
from google import genai
from google.genai import types


API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


class ActionItem(BaseModel):
    category: str = Field(description="transport, electricity, food, or waste")
    action: str = Field(description="Specific, quantified behavioral change")
    estimated_monthly_savings_kg: float = Field(description="Calculated CO2e reduction in kg")
    difficulty: str = Field(description="Easy, Medium, or Hard")


class CarbonCoachingPlan(BaseModel):
    summary: str = Field(description="Comparison against the dataset peer average")
    primary_hotspot: str = Field(description="Highest contributing emission category")
    recommendations: list[ActionItem]
    projected_new_monthly_co2: float


def calculate_benchmarks(df: pd.DataFrame) -> dict[str, float]:
    return {
        "avg_monthly_co2": float(round(df["monthly_carbon_footprint"].mean(), 2)),
        "p25_monthly_co2": float(round(df["monthly_carbon_footprint"].quantile(0.25), 2)),
        "avg_transport_km": float(round(df["transport_km"].mean(), 1)),
        "avg_electricity_kwh": float(round(df["electricity_kwh"].mean(), 1)),
        "avg_meat_meals": float(round(df["meat_meals"].mean(), 1)),
        "avg_waste_kg": float(round(df["waste_kg"].mean(), 1)),
    }


def _create_local_plan(
    user_row: dict, benchmarks: dict[str, float]
) -> CarbonCoachingPlan:
    categories = [
        (
            "transport",
            float(user_row["transport_emissions"]),
            f"Replace 10% of your monthly travel distance ({float(user_row['transport_km']) * 0.1:.1f} km) with walking, cycling, or public transit.",
            min(float(user_row["transport_emissions"]), float(user_row["transport_km"]) * 0.1 * 0.192),
            "Medium",
        ),
        (
            "electricity",
            float(user_row["electricity_emissions"]),
            f"Reduce monthly electricity use by 10% ({float(user_row['electricity_kwh']) * 0.1:.1f} kWh) with efficient lighting and standby-power reduction.",
            min(float(user_row["electricity_emissions"]), float(user_row["electricity_kwh"]) * 0.1 * 0.70),
            "Easy",
        ),
        (
            "food",
            float(user_row["food_emissions"]),
            f"Replace up to 4 of your monthly meat meals with plant-based meals.",
            min(float(user_row["food_emissions"]), min(float(user_row["meat_meals"]), 4) * (3.0 - 0.30)),
            "Easy",
        ),
        (
            "waste",
            float(user_row["waste_emissions"]),
            f"Reduce your monthly waste by 20% ({float(user_row['waste_kg']) * 0.2:.1f} kg) through reuse and recycling.",
            min(float(user_row["waste_emissions"]), float(user_row["waste_kg"]) * 0.2 * 0.50),
            "Easy",
        ),
    ]
    categories.sort(key=lambda category: category[1], reverse=True)

    actions = [
        ActionItem(
            category=category,
            action=action,
            estimated_monthly_savings_kg=round(max(savings, 0.0), 2),
            difficulty=difficulty,
        )
        for category, _, action, savings, difficulty in categories[:3]
    ]

    total_savings = sum(item.estimated_monthly_savings_kg for item in actions)
    total = float(user_row["monthly_carbon_footprint"])
    average = benchmarks["avg_monthly_co2"]
    comparison = "above" if total > average else "at or below"

    return CarbonCoachingPlan(
        summary=f"Your estimated monthly footprint is {total:.1f} kg CO2e, {comparison} the dataset average of {average:.1f} kg CO2e.",
        primary_hotspot=categories[0][0],
        recommendations=actions,
        projected_new_monthly_co2=round(max(total - total_savings, 0.0), 2),
    )


def generate_carbon_plan(
    user_row: dict, benchmarks: dict[str, float]
) -> CarbonCoachingPlan:
    if not API_KEY:
        return _create_local_plan(user_row, benchmarks)

    client = genai.Client(api_key=API_KEY)
    prompt = f"""
    Analyze this individual's monthly footprint against our dataset benchmarks.

    Dataset Benchmarks: {benchmarks}
    Exact Emission Factors: Transport = 0.192 kg/km, Electricity = 0.70 kg/kWh,
    Meat meal = 3.0 kg/meal, Plant meal = 0.30 kg/meal, Waste = 0.50 kg/kg.

    User Profile:
    - Transport: {user_row['transport_km']} km ({user_row['transport_emissions']} kg CO2e)
    - Electricity: {user_row['electricity_kwh']} kWh ({user_row['electricity_emissions']} kg CO2e)
    - Diet: {user_row['meat_meals']} meat meals, {user_row['plant_meals']} plant meals ({user_row['food_emissions']} kg CO2e)
    - Waste: {user_row['waste_kg']} kg ({user_row['waste_emissions']} kg CO2e)
    - Total Monthly Footprint: {user_row['monthly_carbon_footprint']} kg CO2e

    Generate 3 quantified, realistic action items tailored to their specific hotspots.
    """

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction="You are an analytical sustainability coach. Use exact emission factors to compute savings.",
            response_mime_type="application/json",
            response_schema=CarbonCoachingPlan,
            temperature=0.3,
        ),
    )
    if not response.text:
        raise ValueError("Gemini returned an empty response.")
    return CarbonCoachingPlan.model_validate_json(response.text)


def main() -> None:
    dataset_path = Path(__file__).with_name("carbon_footprint_dataset.csv")
    df = pd.read_csv(dataset_path)
    benchmarks = calculate_benchmarks(df)

    sample_user = df.iloc[0].to_dict()
    plan = generate_carbon_plan(sample_user, benchmarks)
    print(plan.model_dump_json(indent=2))


if __name__ == "__main__":
    main()