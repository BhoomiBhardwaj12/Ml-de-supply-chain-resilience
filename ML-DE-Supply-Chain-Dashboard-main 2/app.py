from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import differential_evolution
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="ML-DE Supply Chain Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "sample_supply_chain_data.csv"
LOGO = ROOT / "logo.jpg"
FEATURES = [
    "demand_volatility",
    "supplier_reliability",
    "logistics_delay_risk",
    "inventory_buffer",
    "route_risk",
    "geopolitical_risk",
    "pandemic_pressure",
]


@st.cache_data
def generate_synthetic_data(n: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    demand_volatility = rng.uniform(0.05, 1.0, n)
    supplier_reliability = rng.uniform(0.2, 0.98, n)
    logistics_delay = rng.uniform(0.0, 1.0, n)
    inventory_buffer = rng.uniform(0.0, 1.0, n)
    route_risk = rng.uniform(0.0, 1.0, n)
    geopolitical_risk = rng.uniform(0.0, 1.0, n)
    pandemic_pressure = rng.uniform(0.0, 1.0, n)

    disruption_score = (
        1.3 * demand_volatility
        + 1.8 * (1 - supplier_reliability)
        + 1.5 * logistics_delay
        + 1.2 * route_risk
        + 1.4 * geopolitical_risk
        + 1.1 * pandemic_pressure
        - 0.8 * inventory_buffer
        + rng.normal(0, 0.30, n)
    )
    disruption_event = (disruption_score > 3.45).astype(int)
    recovery_time = np.clip(
        18 + 12 * disruption_event + 10 * logistics_delay + 9 * route_risk + 7 * geopolitical_risk - 6 * inventory_buffer + rng.normal(0, 1.8, n),
        8,
        None,
    )
    operational_cost = 100000 + 18000 * demand_volatility + 16000 * logistics_delay + 12000 * route_risk + 17000 * geopolitical_risk + 12000 * disruption_event - 9000 * inventory_buffer + rng.normal(0, 2800, n)
    service_level = np.clip(96 - 11 * demand_volatility - 9 * logistics_delay - 8 * route_risk - 6 * geopolitical_risk + 8 * inventory_buffer + rng.normal(0, 2.0, n), 60, 99.5)

    return pd.DataFrame(
        {
            "demand_volatility": demand_volatility.round(3),
            "supplier_reliability": supplier_reliability.round(3),
            "logistics_delay_risk": logistics_delay.round(3),
            "inventory_buffer": inventory_buffer.round(3),
            "route_risk": route_risk.round(3),
            "geopolitical_risk": geopolitical_risk.round(3),
            "pandemic_pressure": pandemic_pressure.round(3),
            "disruption_event": disruption_event,
            "recovery_time_hours": recovery_time.round(2),
            "operational_cost_usd": operational_cost.round(2),
            "service_level_pct": service_level.round(2),
        }
    )


@st.cache_data
def load_data(uploaded: bytes | None = None) -> pd.DataFrame:
    if uploaded is not None:
        return pd.read_csv(uploaded)
    if DEFAULT_DATA.exists():
        return pd.read_csv(DEFAULT_DATA)
    return generate_synthetic_data()


@st.cache_resource
def train_models(df: pd.DataFrame):
    X = df[FEATURES]
    y = df["disruption_event"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500),
        "Random Forest": RandomForestClassifier(n_estimators=240, max_depth=7, min_samples_leaf=4, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    benchmark_rows = []
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        benchmark_rows.append(
            {
                "Model": name,
                "Accuracy (%)": round(accuracy_score(y_test, preds) * 100, 2),
                "Precision": round(precision_score(y_test, preds), 3),
                "Recall": round(recall_score(y_test, preds), 3),
                "F1-score": round(f1_score(y_test, preds), 3),
            }
        )
        fitted[name] = model

    bench = pd.DataFrame(benchmark_rows).sort_values("Accuracy (%)", ascending=False).reset_index(drop=True)
    best_name = bench.iloc[0]["Model"]
    best_model = fitted[best_name]
    cm = confusion_matrix(y_test, best_model.predict(X_test))
    feature_scores = get_feature_importance(best_model, FEATURES)
    return {
        "benchmark": bench,
        "best_name": best_name,
        "best_model": best_model,
        "X_test": X_test,
        "y_test": y_test,
        "confusion_matrix": cm,
        "feature_scores": feature_scores,
    }


def get_feature_importance(model, feature_names) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_[0])
    else:
        values = np.zeros(len(feature_names))
    out = pd.DataFrame({"Feature": feature_names, "Importance": values})
    out["Feature"] = out["Feature"].str.replace("_", " ").str.title()
    return out.sort_values("Importance", ascending=False).reset_index(drop=True)


def predict_probability(model, scenario: Dict[str, float]) -> float:
    sample = pd.DataFrame([scenario])[FEATURES]
    prob = float(model.predict_proba(sample)[0, 1])
    return prob


def derive_baseline_metrics(prob: float, s: Dict[str, float]) -> Dict[str, float]:
    cost = 92 + 24 * s["demand_volatility"] + 18 * s["logistics_delay_risk"] + 15 * s["route_risk"] + 17 * s["geopolitical_risk"] + 12 * prob - 8 * s["inventory_buffer"]
    recovery = 30 + 28 * prob + 12 * s["logistics_delay_risk"] + 10 * s["route_risk"] - 6 * s["inventory_buffer"]
    service = np.clip(95 - 11 * s["demand_volatility"] - 8 * s["logistics_delay_risk"] - 7 * s["route_risk"] - 5 * s["geopolitical_risk"] + 6 * s["inventory_buffer"], 55, 99)
    return {"cost_index": float(cost), "recovery_hours": float(recovery), "service_level": float(service)}


def optimize_policy(prob: float, s: Dict[str, float], preference: float) -> Dict[str, float]:
    base = derive_baseline_metrics(prob, s)

    def objective(x: np.ndarray) -> float:
        backup_share, safety_stock_mult, premium_route = x
        mitig = 0.38 * backup_share + 0.22 * (safety_stock_mult - 1.0) + 0.24 * premium_route
        residual_risk = max(0.02, prob * (1 - mitig))

        cost = base["cost_index"] + 24 * backup_share + 10 * (safety_stock_mult - 1.0) + 18 * premium_route
        recovery = max(8.0, base["recovery_hours"] * (1 - 0.42 * backup_share - 0.18 * (safety_stock_mult - 1.0) - 0.22 * premium_route))
        service = min(99.5, base["service_level"] + 4.5 * backup_share + 5.8 * (safety_stock_mult - 1.0) + 3.5 * premium_route)

        risk_weight = 0.9 + 0.8 * preference
        service_weight = 0.45 + 0.55 * preference
        cost_weight = 1.2 - 0.5 * preference
        recovery_weight = 0.9
        return cost_weight * cost + recovery_weight * recovery + 100 * risk_weight * residual_risk - 3.5 * service_weight * service

    result = differential_evolution(
        objective,
        bounds=[(0.0, 0.50), (1.0, 1.60), (0.0, 0.55)],
        maxiter=80,
        popsize=12,
        polish=True,
        seed=42,
    )
    backup_share, safety_stock_mult, premium_route = result.x
    mitig = 0.38 * backup_share + 0.22 * (safety_stock_mult - 1.0) + 0.24 * premium_route
    residual_risk = max(0.02, prob * (1 - mitig))
    optimized_cost = base["cost_index"] + 24 * backup_share + 10 * (safety_stock_mult - 1.0) + 18 * premium_route
    optimized_recovery = max(8.0, base["recovery_hours"] * (1 - 0.42 * backup_share - 0.18 * (safety_stock_mult - 1.0) - 0.22 * premium_route))
    optimized_service = min(99.5, base["service_level"] + 4.5 * backup_share + 5.8 * (safety_stock_mult - 1.0) + 3.5 * premium_route)

    return {
        "backup_share": float(backup_share),
        "safety_stock_mult": float(safety_stock_mult),
        "premium_route": float(premium_route),
        "residual_risk": float(residual_risk),
        "baseline_cost": base["cost_index"],
        "baseline_recovery": base["recovery_hours"],
        "baseline_service": base["service_level"],
        "optimized_cost": float(optimized_cost),
        "optimized_recovery": float(optimized_recovery),
        "optimized_service": float(optimized_service),
        "cost_reduction_pct": float(max(0.0, (base["cost_index"] - optimized_cost) / base["cost_index"] * 100)),
        "recovery_improvement_pct": float(max(0.0, (base["recovery_hours"] - optimized_recovery) / base["recovery_hours"] * 100)),
        "service_gain_pct": float(max(0.0, optimized_service - base["service_level"])),
    }


def paper_benchmark_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Model": ["Logistic Regression", "Random Forest", "Gradient Boosting", "ML-DE (Proposed)"],
            "Accuracy (%)": [84.5, 90.2, 91.0, 93.5],
            "Cost Reduction (%)": [8, 12, 13, 15],
            "Recovery Time Improvement (%)": [10, 18, 20, 25],
        }
    )


def scenario_dict_from_sidebar() -> Dict[str, float]:
    st.sidebar.header("Scenario Controls")
    demand = st.sidebar.slider("Demand volatility", 0.0, 1.0, 0.62, 0.01)
    supplier = st.sidebar.slider("Supplier reliability", 0.0, 1.0, 0.45, 0.01)
    delay = st.sidebar.slider("Logistics delay risk", 0.0, 1.0, 0.58, 0.01)
    inventory = st.sidebar.slider("Inventory buffer", 0.0, 1.0, 0.34, 0.01)
    route = st.sidebar.slider("Route risk", 0.0, 1.0, 0.49, 0.01)
    geo = st.sidebar.slider("Geopolitical risk", 0.0, 1.0, 0.51, 0.01)
    pandemic = st.sidebar.slider("Pandemic pressure", 0.0, 1.0, 0.36, 0.01)
    pref = st.sidebar.slider("Service priority vs cost priority", 0.0, 1.0, 0.55, 0.05)
    return {
        "demand_volatility": demand,
        "supplier_reliability": supplier,
        "logistics_delay_risk": delay,
        "inventory_buffer": inventory,
        "route_risk": route,
        "geopolitical_risk": geo,
        "pandemic_pressure": pandemic,
        "preference": pref,
    }


def main() -> None:
    if LOGO.exists():
        st.sidebar.image(str(LOGO), use_container_width=True)

    st.title("ML-DE for Resilient Supply Chain Disruption Handling")
    st.caption(
        "Interactive demonstrator aligned with the attached research paper. The dashboard uses a synthetic dataset to illustrate the hybrid machine learning and differential evolution workflow."
    )

    uploaded_file = st.sidebar.file_uploader("Optional: upload a CSV with matching feature columns", type=["csv"])
    scenario_all = scenario_dict_from_sidebar()
    preference = scenario_all.pop("preference")
    dataset = load_data(uploaded_file)

    missing_cols = [col for col in FEATURES + ["disruption_event"] if col not in dataset.columns]
    if missing_cols:
        st.error(f"The dataset is missing required columns: {missing_cols}")
        st.stop()

    model_bundle = train_models(dataset)
    best_model = model_bundle["best_model"]
    disruption_prob = predict_probability(best_model, scenario_all)
    optimization = optimize_policy(disruption_prob, scenario_all, preference)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Predicted disruption probability", f"{disruption_prob * 100:.1f}%")
    k2.metric("Backup supplier share", f"{optimization['backup_share'] * 100:.0f}%")
    k3.metric("Safety stock multiplier", f"{optimization['safety_stock_mult']:.2f}x")
    k4.metric("Recovery time improvement", f"{optimization['recovery_improvement_pct']:.1f}%")

    st.info(
        f"Best predictive model on the synthetic benchmark: **{model_bundle['best_name']}**. The optimization engine then converts the predicted risk into a resilient action plan."
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Risk Prediction",
        "Optimization Plan",
        "Comparative Results",
        "Data Explorer",
    ])

    with tab1:
        left, right = st.columns([1, 1])
        with left:
            scenario_frame = pd.DataFrame(
                {
                    "Feature": [f.replace("_", " ").title() for f in FEATURES],
                    "Value": [scenario_all[f] for f in FEATURES],
                }
            )
            fig = px.bar(
                scenario_frame,
                x="Feature",
                y="Value",
                title="Current Scenario Inputs",
            )
            fig.update_layout(xaxis_title=None, yaxis_title="Scaled intensity")
            st.plotly_chart(fig, use_container_width=True)

        with right:
            cm = model_bundle["confusion_matrix"]
            cm_fig = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["No disruption", "Disruption"],
                    y=["No disruption", "Disruption"],
                    colorscale="Reds",
                    text=cm,
                    texttemplate="%{text}",
                )
            )
            cm_fig.update_layout(title="Confusion Matrix of Best Synthetic Model", xaxis_title="Predicted", yaxis_title="Actual")
            st.plotly_chart(cm_fig, use_container_width=True)

        st.subheader("Synthetic model benchmark")
        st.dataframe(model_bundle["benchmark"], use_container_width=True, hide_index=True)

        feat_fig = px.bar(
            model_bundle["feature_scores"],
            x="Importance",
            y="Feature",
            orientation="h",
            title="Feature Importance / Influence",
        )
        feat_fig.update_layout(yaxis_title=None)
        st.plotly_chart(feat_fig, use_container_width=True)

    with tab2:
        col1, col2 = st.columns([0.95, 1.05])
        with col1:
            plan_df = pd.DataFrame(
                {
                    "Decision": ["Backup sourcing", "Safety stock increase", "Premium routing"],
                    "Recommended level": [
                        optimization["backup_share"] * 100,
                        (optimization["safety_stock_mult"] - 1.0) * 100,
                        optimization["premium_route"] * 100,
                    ],
                }
            )
            alloc_fig = px.bar(
                plan_df,
                x="Recommended level",
                y="Decision",
                orientation="h",
                title="Optimized Contingency Allocation",
            )
            alloc_fig.update_layout(xaxis_title="Percentage / increase")
            st.plotly_chart(alloc_fig, use_container_width=True)

        with col2:
            summary = pd.DataFrame(
                {
                    "Metric": ["Cost index", "Recovery time (hours)", "Service level (%)", "Residual risk"],
                    "Baseline": [
                        round(optimization["baseline_cost"], 2),
                        round(optimization["baseline_recovery"], 2),
                        round(optimization["baseline_service"], 2),
                        round(disruption_prob, 3),
                    ],
                    "Optimized": [
                        round(optimization["optimized_cost"], 2),
                        round(optimization["optimized_recovery"], 2),
                        round(optimization["optimized_service"], 2),
                        round(optimization["residual_risk"], 3),
                    ],
                }
            )
            st.dataframe(summary, use_container_width=True, hide_index=True)
            st.success(
                f"Estimated gains: {optimization['cost_reduction_pct']:.1f}% lower cost index, {optimization['recovery_improvement_pct']:.1f}% faster recovery, and +{optimization['service_gain_pct']:.1f} points service level."
            )

        st.markdown(
            "**Interpretation.** A higher predicted disruption probability pushes the optimizer toward more backup sourcing, higher safety stock, and selective premium routing. The service-priority slider changes the trade-off between resilience and cost."
        )

    with tab3:
        paper_df = paper_benchmark_table()
        st.subheader("Paper-reported comparison")
        st.dataframe(paper_df, use_container_width=True, hide_index=True)

        metric_choice = st.selectbox(
            "Select metric to visualize",
            ["Accuracy (%)", "Cost Reduction (%)", "Recovery Time Improvement (%)"],
            index=0,
        )
        metric_fig = px.bar(paper_df, x="Model", y=metric_choice, title=f"{metric_choice} across models")
        st.plotly_chart(metric_fig, use_container_width=True)

        st.caption(
            "The values in this section reproduce the comparative outcomes stated in the research paper, while the other tabs demonstrate the same framework through synthetic data and an interactive optimization layer."
        )

    with tab4:
        st.subheader("Dataset preview")
        st.dataframe(dataset.head(20), use_container_width=True)

        stats = dataset[FEATURES + ["recovery_time_hours", "operational_cost_usd", "service_level_pct"]].describe().T
        st.subheader("Descriptive statistics")
        st.dataframe(stats, use_container_width=True)

    with st.expander("Assumptions and limitations"):
        st.write(
            "This dashboard is a teaching and demonstration tool. The bundled dataset is synthetic, and the optimization objective is intentionally simplified so the research framework can be understood and showcased interactively."
        )


if __name__ == "__main__":
    main()
