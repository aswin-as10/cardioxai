"""ML inference, exact Linear SHAP attribution, and chart/explanation generation."""

import base64
import io
import threading
from typing import Any

import joblib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from config import MODEL_DIR

FEATURE_LABELS = {
    "age": "Age (Years)",
    "sex": "Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure",
    "chol": "Serum Cholesterol",
    "fbs": "Fasting Blood Sugar",
    "restecg": "Resting ECG",
    "thalach": "Max Heart Rate",
    "exang": "Exercise Induced Angina",
    "oldpeak": "ST Depression",
    "slope": "ST Segment Slope",
    "ca": "Major Vessels",
    "thal": "Thalassemia",
}

FEATURE_UNITS = {
    "age": "yrs",
    "trestbps": "mm Hg",
    "chol": "mg/dl",
    "thalach": "bpm",
    "oldpeak": "",
}

RISK_EXPLANATIONS = {
    "age": {
        "high": "Advanced age is a well-established non-modifiable risk factor for cardiovascular disease.",
        "low": "Younger age provides natural baseline protection against cardiovascular disease.",
    },
    "oldpeak": {
        "high": "Elevated ST depression indicates abnormal cardiac stress response during exercise.",
        "low": "Minimal ST depression suggests healthy cardiac response to physical stress.",
    },
    "ca": {
        "high": "Multiple major vessels with blockage indicates structural coronary artery involvement.",
        "low": "Absence of major vessel blockage significantly reduces structural cardiac risk.",
    },
    "thal": {
        "high": "Thalassemia result indicates abnormal myocardial perfusion and compromised blood flow.",
        "low": "Thalassemia result does not indicate significant perfusion abnormality.",
    },
    "exang": {
        "high": "Exercise-induced angina shows cardiac symptoms triggered by physical stress.",
        "low": "No exercise-induced angina indicates good cardiac stress tolerance.",
    },
    "trestbps": {
        "high": "Elevated resting blood pressure increases cardiac workload significantly.",
        "low": "Blood pressure is within a relatively controlled and safer range.",
    },
    "chol": {
        "high": "High cholesterol may contribute to arterial plaque formation and atherosclerosis.",
        "low": "Cholesterol level does not indicate severe lipid-related cardiovascular risk.",
    },
    "fbs": {
        "high": "Elevated fasting blood sugar suggests metabolic imbalance linked to cardiovascular complications.",
        "low": "Normal fasting blood sugar indicates healthy metabolic function.",
    },
    "slope": {
        "high": "ST segment slope pattern is associated with higher cardiac stress under exercise.",
        "low": "ST segment slope does not indicate concerning cardiac stress patterns.",
    },
    "sex": {
        "high": "Male sex is statistically associated with increased prevalence of coronary artery disease.",
        "low": "Female sex is associated with lower baseline cardiovascular risk in most age groups.",
    },
    "cp": {
        "high": "Chest pain pattern corresponds to clinically significant angina type.",
        "low": "Reported chest pain type does not correspond to high-risk angina patterns.",
    },
    "thalach": {
        "high": "Lower maximum heart rate may indicate reduced cardiac fitness or chronotropic incompetence.",
        "low": "High maximum heart rate indicates excellent exercise tolerance and cardiac fitness.",
    },
    "restecg": {
        "high": "ECG abnormalities suggest underlying electrical or structural cardiac issues.",
        "low": "Normal resting ECG indicates healthy baseline cardiac electrical activity.",
    },
}

_plot_lock = threading.Lock()

model = joblib.load(MODEL_DIR / "logistic_model.pkl")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")
metadata: dict[str, Any] = joblib.load(MODEL_DIR / "metadata.pkl")

feature_order: list[str] = metadata["feature_order"]
numerical_features: list[str] = metadata["numerical_features"]
feature_means: dict[str, float] = metadata.get("feature_means", {})
_num_idx = [feature_order.index(f) for f in numerical_features]

# Expected feature vector in model input space (0 for standardized numericals, training mean for raw categoricals)
_expected_scaled = np.array(
    [0.0 if f in numerical_features else float(feature_means.get(f, 0.0)) for f in feature_order],
    dtype=float,
)


def _scale_features(input_dict: dict[str, float]) -> np.ndarray:
    x_raw = np.array([input_dict[col] for col in feature_order], dtype=float)
    x_scaled = x_raw.copy()
    x_scaled[_num_idx] = scaler.transform(x_raw[_num_idx].reshape(1, -1))[0]
    return x_scaled


def compute_linear_shap(x_scaled: np.ndarray) -> np.ndarray:
    """Compute exact Linear SHAP attributions phi_i = coef_i * (x_i - E[x_i])."""
    coefs = model.coef_[0]
    return coefs * (x_scaled - _expected_scaled)


def build_shap_chart(shap_vector: np.ndarray, feature_names: list[str]) -> str:
    """Render a thread-safe horizontal bar SHAP chart encoded as base64 PNG."""
    sorted_idx = np.argsort(np.abs(shap_vector))[-10:]
    vals = shap_vector[sorted_idx]
    names = [FEATURE_LABELS.get(feature_names[i], feature_names[i]) for i in sorted_idx]
    bar_colors = ["#ef4444" if v > 0 else "#22c55e" for v in vals]

    with _plot_lock:
        fig = Figure(figsize=(9, 5), facecolor="#f8fafc")
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.set_facecolor("#f8fafc")

        ax.barh(names, vals, color=bar_colors, height=0.55, edgecolor="none")
        ax.axvline(0, color="#94a3b8", linewidth=1.0, alpha=0.8)
        ax.tick_params(colors="#1e3a5f", labelsize=9.5, length=0)
        for spine in ("top", "right", "bottom", "left"):
            ax.spines[spine].set_visible(False)

        ax.set_xlabel("SHAP Value (Feature Impact on Risk Score)", color="#475569", fontsize=9)
        ax.set_title(
            "Explainable AI — Feature Contribution Analysis",
            color="#0f172a",
            fontsize=11,
            fontweight="bold",
            pad=12,
        )
        ax.tick_params(axis="y", labelcolor="#1e3a5f")
        ax.tick_params(axis="x", labelcolor="#64748b")

        red_patch = mpatches.Patch(color="#ef4444", label="Increases Risk")
        green_patch = mpatches.Patch(color="#22c55e", label="Decreases Risk")
        ax.legend(
            handles=[red_patch, green_patch],
            loc="lower right",
            fontsize=8,
            framealpha=0.9,
            edgecolor="#e2e8f0",
        )

        fig.tight_layout(pad=1.5)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="#f8fafc", edgecolor="none")
        fig.clf()

    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def generate_clinical_explanation(
    input_dict: dict[str, float], shap_vector: np.ndarray, prob: float
) -> dict[str, Any]:
    contribution_df = pd.DataFrame({"feature": feature_order, "impact": shap_vector}).sort_values(
        by="impact", key=abs, ascending=False
    )

    risk_factors = []
    protective_factors = []

    for _, row in contribution_df.iterrows():
        feat = str(row["feature"])
        impact = float(row["impact"])
        value = input_dict.get(feat)
        label = FEATURE_LABELS.get(feat, feat)
        direction = "high" if impact > 0 else "low"
        explanation = RISK_EXPLANATIONS.get(feat, {}).get(
            direction, f"{label} is influencing the prediction."
        )
        unit = FEATURE_UNITS.get(feat, "")
        val_str = f"{value} {unit}".strip() if unit else str(value)

        entry = {
            "feature": feat,
            "label": label,
            "value": val_str,
            "impact": round(impact, 4),
            "explanation": explanation,
        }
        if impact > 0 and len(risk_factors) < 5:
            risk_factors.append(entry)
        elif impact < 0 and len(protective_factors) < 5:
            protective_factors.append(entry)

    if prob > 0.7:
        overall = (
            "High cardiovascular risk detected. Multiple significant clinical risk factors are present. "
            "Comprehensive cardiovascular evaluation including stress testing and coronary imaging is strongly recommended."
        )
    elif prob > 0.4:
        overall = (
            "Moderate cardiovascular risk detected. Some clinical parameters warrant further diagnostic screening. "
            "Consultation with a cardiologist and lifestyle risk factor assessment is advised."
        )
    else:
        overall = (
            "Low cardiovascular risk detected. Most evaluated clinical indicators appear within safer physiological ranges. "
            "Continued preventive health practices and routine check-ups are recommended."
        )

    return {
        "risk_factors": risk_factors,
        "protective_factors": protective_factors,
        "overall_assessment": overall,
    }


def run_prediction(input_dict: dict[str, float]) -> dict[str, Any]:
    """Run risk prediction, Linear SHAP attribution, chart rendering, and clinical explanation."""
    x_scaled = _scale_features(input_dict)
    prob = float(model.predict_proba(x_scaled.reshape(1, -1))[0][1])
    shap_vector = compute_linear_shap(x_scaled)
    shap_chart_b64 = build_shap_chart(shap_vector, feature_order)
    explanation = generate_clinical_explanation(input_dict, shap_vector, prob)

    shap_data = [
        {"feature": f, "label": FEATURE_LABELS.get(f, f), "impact": round(float(v), 5)}
        for f, v in zip(feature_order, shap_vector)
    ]

    return {
        "probability": round(prob, 4),
        "prediction": 1 if prob > 0.5 else 0,
        "risk_level": "high" if prob > 0.7 else ("moderate" if prob > 0.4 else "low"),
        "shap_vector": shap_vector,
        "shap_chart": shap_chart_b64,
        "shap_values": shap_data,
        "explanation": explanation,
        "model_info": {
            "name": "Logistic Regression",
            "dataset": "Cleveland Heart Disease",
            "accuracy": round(metadata["lr_accuracy"] * 100, 1),
            "auc": round(metadata["lr_auc"], 4),
            "xai_method": "Linear SHAP",
        },
    }
