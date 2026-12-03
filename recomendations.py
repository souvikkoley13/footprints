import os
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field
from google import genai
from google.genai import types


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
        "avg_monthly_co2": round(df["monthly_carbon_footprint"].mean(), 2),
        "p25_monthly_co2": round(df["monthly_carbon_footprint"].quantile(0.25), 2),
        "avg_transport_km": round(df["transport_km"].mean(), 1),
        "avg_electricity_kwh": round(df["electricity_kwh"].mean(), 1),
        "avg_meat_meals": round(df["meat_meals"].mean(), 1),
        "avg_waste_kg": round(df["waste_kg"].mean(), 1),
    }


def generate_carbon_plan(
    user_row: dict, benchmarks: dict[str, float]
) -> CarbonCoachingPlan:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set the GEMINI_API_KEY environment variable before running.")

    client = genai.Client(api_key=api_key)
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
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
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