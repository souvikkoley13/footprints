from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from neural_network_generator import Neural_Network
from recomendations import API_KEY, calculate_benchmarks, generate_carbon_plan


INPUT_COLUMNS = [
    "transport_km",
    "electricity_kwh",
    "meat_meals",
    "plant_meals",
    "waste_kg",
]
OUTPUT_COLUMNS = [
    "transport_emissions",
    "electricity_emissions",
    "food_emissions",
    "waste_emissions",
    "monthly_carbon_footprint",
    "annual_carbon_footprint",
]
FOOTPRINT_TIERS = [
    ("Best", "Bright Gold", "#FACC15"),
    ("Low", "Rich Gold", "#CA8A04"),
    ("Moderate", "Muted Olive", "#787143"),
    ("High", "Dark Slate", "#3F3F36"),
    ("Worst", "Pure Carbon", "#121212"),
]
ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_resources():
    model_path = ROOT / "trained_model.npz"
    x_scaler_path = ROOT / "X_scaler.pkl"
    y_scaler_path = ROOT / "y_scaler.pkl"
    dataset_path = ROOT / "carbon_footprint_dataset.csv"

    for path in (model_path, x_scaler_path, y_scaler_path, dataset_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required FootPrints file was not found: {path.name}")

    with np.load(model_path) as saved_model:
        required_weights = {"W1", "b1", "W2", "b2"}
        missing_weights = required_weights.difference(saved_model.files)
        if missing_weights:
            raise ValueError(f"Model file is missing weights: {', '.join(sorted(missing_weights))}")
        weights = {name: saved_model[name] for name in required_weights}

    x_scaler = joblib.load(x_scaler_path)
    y_scaler = joblib.load(y_scaler_path)
    dataset = pd.read_csv(dataset_path)

    missing_columns = set(INPUT_COLUMNS + OUTPUT_COLUMNS).difference(dataset.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    model = Neural_Network(
        input_size=weights["W1"].shape[0],
        hidden_size=weights["W1"].shape[1],
        output_size=weights["W2"].shape[1],
        learning_rate=0.0005,
    )
    for name, value in weights.items():
        setattr(model, name, value)

    if model.W1.shape[0] != len(INPUT_COLUMNS) or model.W2.shape[1] != len(OUTPUT_COLUMNS):
        raise ValueError("The saved model dimensions do not match FootPrints input/output columns.")
    if x_scaler.n_features_in_ != len(INPUT_COLUMNS):
        raise ValueError("X_scaler.pkl does not match the five FootPrints input features.")
    if y_scaler.n_features_in_ != len(OUTPUT_COLUMNS):
        raise ValueError("y_scaler.pkl does not match the six FootPrints prediction outputs.")

    footprint_distribution = np.sort(
        dataset["monthly_carbon_footprint"].to_numpy(dtype=float)
    )
    footprint_cutoffs = np.quantile(footprint_distribution, [0.2, 0.4, 0.6, 0.8])
    return (
        model,
        x_scaler,
        y_scaler,
        calculate_benchmarks(dataset),
        footprint_distribution,
        footprint_cutoffs,
    )


def estimate_footprint(
    model: Neural_Network, x_scaler, y_scaler, profile: dict[str, float]
) -> dict[str, float]:
    inputs = pd.DataFrame([profile], columns=INPUT_COLUMNS)
    scaled_inputs = x_scaler.transform(inputs)
    scaled_predictions = model.predict(scaled_inputs)
    predictions = y_scaler.inverse_transform(scaled_predictions)[0]
    return {
        name: max(float(value), 0.0)
        for name, value in zip(OUTPUT_COLUMNS, predictions)
    }


def footprint_rating(
    monthly_footprint: float,
    distribution: np.ndarray,
    cutoffs: np.ndarray,
) -> tuple[tuple[str, str, str], float]:
    percentile = float(
        np.searchsorted(distribution, monthly_footprint, side="right")
        / len(distribution)
    )
    tier_index = int(np.searchsorted(cutoffs, monthly_footprint, side="left"))
    return FOOTPRINT_TIERS[tier_index], percentile


def darken_hex_color(color: str, factor: float = 0.82) -> str:
    channels = [int(color[index:index + 2], 16) for index in (1, 3, 5)]
    return "#" + "".join(f"{round(channel * factor):02X}" for channel in channels)


def create_footprint_svg(fill_color: str) -> str:
    sole_path = (
        "M268 116 C236 116 201 122 182 141 C164 159 158 181 169 202 "
        "C177 220 193 237 202 255 C215 282 215 306 208 333 "
        "C200 365 187 395 183 423 C179 450 188 469 208 482 "
        "C229 495 258 500 282 490 C308 479 327 455 338 425 "
        "C351 390 359 350 367 312 C376 270 382 229 377 193 "
        "C374 162 356 139 330 126 C311 117 289 114 268 116 Z"
    )
    toes = [
        '<ellipse cx="148" cy="83" rx="37" ry="51" transform="rotate(-14 148 83)"/>',
        '<ellipse cx="224" cy="60" rx="28" ry="40"/>',
        '<ellipse cx="285" cy="66" rx="26" ry="36"/>',
        '<ellipse cx="340" cy="84" rx="23" ry="34" transform="rotate(12 340 84)"/>',
        '<ellipse cx="385" cy="118" rx="19" ry="28" transform="rotate(22 385 118)"/>',
    ]
    toe_shapes = "\n".join(toes)
    shaded_color = darken_hex_color(fill_color)
    return f"""
    <svg viewBox="0 0 512 512" role="img"
         aria-label="Footprint illustration colored by monthly emissions tier">
      <defs>
        <clipPath id="foot-shape">
          <path d="{sole_path}"/>
          {toe_shapes}
        </clipPath>
        <linearGradient id="tier-gradient" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="{fill_color}"/>
          <stop offset="100%" stop-color="{shaded_color}"/>
        </linearGradient>
      </defs>
      <g clip-path="url(#foot-shape)">
        <rect width="512" height="512" fill="url(#tier-gradient)"/>
      </g>
      <g fill="none" stroke="#625D4E" stroke-width="6">
        <path d="{sole_path}"/>
        {toe_shapes}
      </g>
    </svg>
    """


def main() -> None:
    st.set_page_config(
        page_title="FootPrints | Carbon footprint",
        page_icon="🌿",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        :root { --forest: #164b38; --leaf: #5da77b; --mist: #f3f7f3; --ink: #20342b; }
        .stApp { background: var(--mist); color: var(--ink); }
        .block-container { max-width: 1240px; padding: 2rem 2rem 3rem; }
        [data-testid="stSidebar"] { background: #edf4ed; border-right: 1px solid #dfe9df; }
        [data-testid="stSidebar"] .block-container { padding: 1.5rem 1rem; }
        [data-testid="stMetric"] {
            background: #fff; padding: 1.15rem 1.3rem; border-radius: 16px;
            border: 1px solid #e3ebe4; box-shadow: 0 5px 18px rgba(27, 62, 43, .04);
        }
        [data-testid="stMetricLabel"] p { color: #64746a; font-size: .88rem; }
        [data-testid="stMetricValue"] { color: var(--forest); }
        .brand { display: flex; align-items: center; gap: .7rem; margin-bottom: 1.5rem; }
        .brand-mark {
            display: grid; place-items: center; width: 2.5rem; height: 2.5rem;
            border-radius: 12px; color: white; background: var(--forest);
            font-weight: 800; font-size: 1.2rem;
        }
        .brand-name { color: var(--forest); font-size: 1.2rem; font-weight: 750; }
        .brand-caption { color: #738078; font-size: .78rem; }
        .hero {
            padding: 2.4rem 2.6rem; margin: .4rem 0 1.5rem; border-radius: 24px;
            color: white; background: linear-gradient(120deg, #123f30 0%, #216348 58%, #68a878 100%);
            box-shadow: 0 16px 36px rgba(25, 77, 52, .16);
        }
        .hero-kicker { color: #c9e8d2; letter-spacing: .13em; font-weight: 700; font-size: .72rem; }
        .hero h1 { color: white; font-size: clamp(2rem, 4vw, 3.15rem); line-height: 1.1; margin: .6rem 0; }
        .hero p { color: #e3f1e7; font-size: 1.02rem; max-width: 680px; margin: 0; }
        .status-pill {
            display: inline-block; border: 1px solid #dce9df; background: #fff;
            color: #375d46; border-radius: 999px; padding: .38rem .75rem;
            font-size: .78rem; font-weight: 650; margin: .15rem 0 1rem;
        }
        .footprint-display { text-align: center; padding: .3rem 0; }
        .footprint-display svg { width: min(100%, 270px); height: auto; }
        .footprint-gradient {
            height: 12px; border-radius: 999px;
            background: linear-gradient(90deg, #FACC15, #CA8A04, #787143, #3F3F36, #121212);
            margin: .5rem 0;
        }
        .footprint-legend {
            display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: .25rem; color: #64746a; font-size: .68rem; text-align: center;
        }
        .footprint-legend-item { display: flex; flex-direction: column; align-items: center; gap: .2rem; }
        .footprint-legend-swatch { width: .65rem; height: .65rem; border-radius: 50%; }
        div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
            background: var(--forest); border-color: var(--forest); border-radius: 10px;
            min-height: 2.8rem; font-weight: 650;
        }
        div.stButton > button[kind="primary"]:hover,
        div.stFormSubmitButton > button[kind="primary"]:hover {
            background: #216348; border-color: #216348;
        }
        @media (max-width: 700px) {
            .block-container { padding: 1.2rem 1rem 2rem; }
            .hero { padding: 1.7rem 1.4rem; border-radius: 18px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    (
        model,
        x_scaler,
        y_scaler,
        benchmarks,
        footprint_distribution,
        footprint_cutoffs,
    ) = load_resources()
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">F</div>
            <div><div class="brand-name">FootPrints</div>
            <div class="brand-caption">Your personal climate dashboard</div></div>
        </div>
        <section class="hero">
            <div class="hero-kicker">SMALL SHIFTS. MEASURABLE CHANGE.</div>
            <h1>Make your footprint<br>mean a little less.</h1>
            <p>Understand the impact of your everyday habits and find practical ways
            to make your next month lighter.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    mode = "GEMINI AI RECOMMENDATIONS" if API_KEY else "PERSONALIZED OFFLINE RECOMMENDATIONS"
    st.markdown(f'<span class="status-pill">● &nbsp;{mode}</span>', unsafe_allow_html=True)

    st.sidebar.markdown(
        """
        <div class="brand">
            <div class="brand-mark">F</div>
            <div><div class="brand-name">Your profile</div>
            <div class="brand-caption">Monthly activity</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.sidebar.form("footprint_profile"):
        st.caption("Use your typical monthly amounts.")
        st.markdown("**Getting around**")
        transport_km = st.number_input(
            "Travel distance by vehicle · km", min_value=0.0, max_value=10000.0,
            value=float(round(benchmarks["avg_transport_km"])), step=10.0,
        )
        st.markdown("**At home**")
        electricity_kwh = st.number_input(
            "Electricity · kWh", min_value=0.0, max_value=5000.0,
            value=float(round(benchmarks["avg_electricity_kwh"])), step=10.0,
        )
        waste_kg = st.number_input(
            "Waste · kg", min_value=0.0, max_value=1000.0,
            value=float(round(benchmarks["avg_waste_kg"], 1)), step=1.0,
        )
        st.markdown("**What you eat**")
        meat_meals = st.number_input(
            "Meat meals", min_value=0, max_value=300,
            value=int(round(benchmarks["avg_meat_meals"])), step=1,
        )
        plant_meals = st.number_input(
            "Plant-based meals", min_value=0, max_value=300, value=50, step=1,
        )
        submitted = st.form_submit_button(
            "Calculate my footprint", type="primary", use_container_width=True
        )
    profile = {
        "transport_km": transport_km,
        "electricity_kwh": electricity_kwh,
        "meat_meals": meat_meals,
        "plant_meals": plant_meals,
        "waste_kg": waste_kg,
    }

    if submitted:
        predictions = estimate_footprint(model, x_scaler, y_scaler, profile)
        recommendation_profile = {**profile, **predictions}
        plan = generate_carbon_plan(recommendation_profile, benchmarks)
        st.session_state["footprint_predictions"] = predictions
        st.session_state["carbon_plan"] = plan

    predictions = st.session_state.get("footprint_predictions")
    plan = st.session_state.get("carbon_plan")
    if predictions is None or plan is None:
        st.markdown(
            """
            <div style="background:#fff;border:1px solid #e3ebe4;border-radius:18px;
                        padding:1.6rem 1.8rem;color:#52635a">
                <strong style="color:#164b38;font-size:1.05rem">Your impact story starts here</strong>
                <p style="margin:.45rem 0 0">Add your monthly activity in the profile panel
                and calculate your footprint to see your estimate, biggest contributors,
                and a few practical next steps.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown("### Your monthly snapshot")
    monthly = predictions["monthly_carbon_footprint"]
    annual = predictions["annual_carbon_footprint"]
    monthly_delta = monthly - benchmarks["avg_monthly_co2"]
    metric_monthly, metric_annual, metric_average = st.columns(3)
    metric_monthly.metric("Your monthly footprint", f"{monthly:,.1f} kg CO₂e")
    metric_annual.metric(
        "Estimated yearly footprint · kg CO₂e",
        f"{annual:,.0f}",
    )
    metric_average.metric(
        "Monthly dataset average",
        f"{benchmarks['avg_monthly_co2']:,.1f} kg CO₂e",
        delta=f"{monthly_delta:+,.1f} kg vs dataset average",
        delta_color="inverse",
    )

    (tier, percentile) = footprint_rating(
        monthly, footprint_distribution, footprint_cutoffs
    )
    tier_name, color_name, tier_color = tier
    chip_text_color = "#FFFFFF" if tier_name in {"High", "Worst"} else "#121212"
    footprint_col, scale_col = st.columns([0.8, 1.2], gap="large")
    with footprint_col:
        with st.container(border=True):
            st.markdown("#### Your footprint, in color")
            st.markdown(
                f'<div class="footprint-display">'
                f'{create_footprint_svg(tier_color)}</div>'
                f'<div style="text-align:center"><span style="display:inline-block;'
                f'background:{tier_color};color:{chip_text_color};padding:.35rem .8rem;'
                f'border-radius:999px;font-weight:700;font-size:.82rem">'
                f'{tier_name.upper()} · {color_name}</span></div>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"{monthly:,.1f} kg CO₂e/month · higher than about {percentile:.0%} "
                "of dataset profiles"
            )
    with scale_col:
        with st.container(border=True):
            st.markdown("#### How to read your footprint")
            st.write(
                "The whole footprint changes color with your monthly emissions: gold "
                "means a lower footprint, while charcoal means a higher one."
            )
            st.markdown('<div class="footprint-gradient"></div>', unsafe_allow_html=True)
            legend = "".join(
                f'<div class="footprint-legend-item" title="{tier_name} · {color_name}">'
                f'<span class="footprint-legend-swatch" style="background:{color}"></span>'
                f'<span>{tier_name}</span></div>'
                for tier_name, color_name, color in FOOTPRINT_TIERS
            )
            st.markdown(
                f'<div class="footprint-legend">{legend}</div>',
                unsafe_allow_html=True,
            )
            st.markdown("")
            st.progress(
                round(percentile, 2),
                text=f"Dataset-relative footprint level · {percentile:.0%}",
            )
            st.caption(
                "Tier boundaries use the dataset's monthly-footprint quintiles "
                "(20% groups)."
            )

    st.markdown("")
    chart_col, insight_col = st.columns([1.2, 0.8], gap="large")
    with chart_col:
        with st.container(border=True):
            st.markdown("#### Where your footprint comes from")
            st.caption("Estimated monthly emissions · kg CO₂e")
            category_values = pd.DataFrame(
                {
                    "Category": ["Transport", "Electricity", "Food", "Waste"],
                    "kg CO₂e": [
                        predictions["transport_emissions"],
                        predictions["electricity_emissions"],
                        predictions["food_emissions"],
                        predictions["waste_emissions"],
                    ],
                }
            ).set_index("Category")
            st.bar_chart(category_values, color="#4d9568", height=260)
    with insight_col:
        with st.container(border=True):
            st.markdown("#### A quick read")
            st.write(plan.summary)
            st.markdown(
                f'<div style="background:#edf5ee;border-radius:12px;padding:1rem">'
                f'<div style="color:#6b7a70;font-size:.8rem">BIGGEST OPPORTUNITY</div>'
                f'<div style="color:#164b38;font-size:1.35rem;font-weight:700;margin-top:.25rem">'
                f'{plan.primary_hotspot.title()}</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown("")
            st.metric(
                "With these changes",
                f"{plan.projected_new_monthly_co2:,.1f} kg CO₂e / month",
                delta=f"-{monthly - plan.projected_new_monthly_co2:,.1f} kg potential",
                delta_color="normal",
            )

    st.markdown("### Your next best steps")
    st.caption("Small, realistic changes can add up over the month.")
    recommendation_columns = st.columns(2, gap="medium")
    for index, item in enumerate(plan.recommendations):
        with recommendation_columns[index % 2]:
            with st.container(border=True):
                st.markdown(
                    f"**0{index + 1} &nbsp;·&nbsp; {item.category.title()}**"
                    f" &nbsp;&nbsp;`{item.difficulty}`"
                )
                st.write(item.action)
                st.markdown(
                    f'<span style="color:#347451;font-weight:700">'
                    f'↓ {item.estimated_monthly_savings_kg:.1f} kg CO₂e / month</span>',
                    unsafe_allow_html=True,
                )
    st.markdown(
        "<div style='text-align:center;color:#839087;font-size:.78rem;padding-top:1.5rem'>"
        "FootPrints estimates are informational and are not a verified carbon audit."
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
