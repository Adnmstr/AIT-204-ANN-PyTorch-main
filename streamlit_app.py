# streamlit_app.py
import os
import json
import joblib
import numpy as np
import streamlit as st

import torch
import torch.nn as nn

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_20newsgroups
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

st.set_page_config(page_title="20 Newsgroups ANN Classifier", layout="wide")


# =========================
# Model definition (must match train_export.py architecture)
# =========================
class NewsMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.0),  # dropout disabled for inference
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.0),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# =========================
# Load artifacts once
# =========================
@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load("vectorizer.pkl")

    with open("label_names.json", "r") as f:
        label_names = json.load(f)

    input_dim = len(vectorizer.get_feature_names_out())
    num_classes = len(label_names)

    model = NewsMLP(input_dim=input_dim, num_classes=num_classes)
    state = torch.load("model_state_dict.pt", map_location=torch.device("cpu"))
    model.load_state_dict(state)
    model.eval()

    return vectorizer, label_names, model


# =========================
# Optional: load saved metrics from training run
# =========================
def try_load_saved_metrics():
    """
    If you save these from train_export.py, the app will display them instantly.
    Expected optional files:
    - metrics.json
    - classification_report.txt
    - confusion_matrix.npy  (or .json)
    - confusion_matrix.png  (optional)
    """
    metrics = None
    report_text = None
    cm = None
    cm_png_path = None

    if os.path.exists("metrics.json"):
        with open("metrics.json", "r") as f:
            metrics = json.load(f)

    if os.path.exists("classification_report.txt"):
        with open("classification_report.txt", "r", encoding="utf-8") as f:
            report_text = f.read()

    if os.path.exists("confusion_matrix.npy"):
        cm = np.load("confusion_matrix.npy")

    if os.path.exists("confusion_matrix.png"):
        cm_png_path = "confusion_matrix.png"

    return metrics, report_text, cm, cm_png_path

def multiclass_specificity_from_cm(cm: np.ndarray) -> float:
    """
    Computes macro-averaged specificity for multiclass classification
    using a one-vs-rest approach per class.

    Specificity_k = TN_k / (TN_k + FP_k)
    Returns macro average across classes.
    """
    total = cm.sum()
    specifics = []

    for k in range(cm.shape[0]):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        tn = total - (tp + fp + fn)

        denom = (tn + fp)
        spec_k = (tn / denom) if denom > 0 else 0.0
        specifics.append(spec_k)

    return float(np.mean(specifics))

def metrics_from_cm(cm: np.ndarray) -> dict:
    total = cm.sum()
    acc = float(np.trace(cm) / total) if total > 0 else 0.0

    # Per-class one-vs-rest terms
    K = cm.shape[0]
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp
    tn = total - (tp + fp + fn)

    # Precision/Recall/F1 per class
    precision_k = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
    recall_k = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
    f1_k = np.divide(
        2 * precision_k * recall_k,
        precision_k + recall_k,
        out=np.zeros_like(tp),
        where=(precision_k + recall_k) != 0
    )

    # Specificity per class
    specificity_k = np.divide(tn, tn + fp, out=np.zeros_like(tp), where=(tn + fp) != 0)

    return {
        "accuracy": acc,
        "precision_macro": float(np.mean(precision_k)),
        "recall_macro": float(np.mean(recall_k)),
        "f1_macro": float(np.mean(f1_k)),
        "specificity_macro": float(np.mean(specificity_k)),
        "n_samples": int(total),
    }


# =========================
# Optional: compute metrics in-app (cached)
# =========================
@st.cache_data
def compute_test_metrics_in_app():
    """
    Computes evaluation metrics by downloading 20 Newsgroups, vectorizing
    with the saved TF-IDF vectorizer, and evaluating the saved model.
    Cached so it runs once per app session.
    """
    vectorizer, label_names, model = load_artifacts()

    data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
    X_raw, y_true = data.data, data.target

    X = vectorizer.transform(X_raw).toarray()
    X_t = torch.tensor(X, dtype=torch.float32)

    with torch.no_grad():
        logits = model(X_t)
        y_pred = logits.argmax(dim=1).cpu().numpy()

    acc = accuracy_score(y_true, y_pred)

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    report = classification_report(
        y_true, y_pred, target_names=label_names, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred)
    specificity_macro = multiclass_specificity_from_cm(cm)

    metrics = {
        "accuracy": float(acc),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(prec_weighted),
        "recall_weighted": float(rec_weighted),
        "f1_weighted": float(f1_weighted),
        "specificity_macro": float(specificity_macro),
        "n_samples": int(len(y_true)),
    }

    return metrics, report, cm


def plot_confusion_matrix_heatmap(cm, label_names):
    fig = plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        square=True,
        cbar=True
    )
    plt.title("Confusion Matrix (20 Newsgroups)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    return fig



# =========================
# UI
# =========================
st.title("🧠 20 Newsgroups Text Classifier (ANN + TF-IDF)")
st.write(
    "This app loads a trained PyTorch ANN (2 hidden layers) and a TF-IDF vectorizer to classify text into one of 20 newsgroups."
)

vectorizer, label_names, model = load_artifacts()

tab_predict, tab_metrics = st.tabs(["🔮 Predict", "📊 Metrics"])


# -------------------------
# Predict tab
# -------------------------
with tab_predict:
    st.subheader("Classify a new text document")

    with st.form("predict_form"):
        user_text = st.text_area("Enter a text document:", height=180)
        submitted = st.form_submit_button("Predict")

    if submitted:
        if not user_text.strip():
            st.warning("Please enter some text.")
        else:
            X = vectorizer.transform([user_text]).toarray()
            X_t = torch.tensor(X, dtype=torch.float32)

            with torch.no_grad():
                logits = model(X_t)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

            pred_idx = int(np.argmax(probs))
            st.success(f"**Predicted category:** {label_names[pred_idx]}")

            # Top-k probabilities
            top_k = 5
            top_idx = np.argsort(probs)[::-1][:top_k]
            st.write("**Top probabilities:**")
            for i in top_idx:
                st.write(f"- {label_names[int(i)]}: {probs[int(i)]:.4f}")


# -------------------------
# Metrics tab
# -------------------------
with tab_metrics:
    st.subheader("Model Evaluation Metrics")

    # Try to load saved metrics first
    metrics, report_text, cm, cm_png_path = try_load_saved_metrics()

    # If metrics.json is missing but confusion_matrix.npy exists, compute the required metrics from cm
    if metrics is None and cm is not None:
        metrics = metrics_from_cm(cm)

    if metrics is not None or report_text is not None or cm is not None or cm_png_path is not None:
        st.info("Loaded saved evaluation artifacts from disk (recommended for deployment).")

        if metrics is not None:
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
            c2.metric("Precision", f"{metrics.get('precision_macro', 0):.4f}")      # macro
            c3.metric("Recall", f"{metrics.get('recall_macro', 0):.4f}")            # macro
            c4.metric("F1-Score", f"{metrics.get('f1_macro', 0):.4f}")              # macro
            c5.metric("Specificity", f"{metrics.get('specificity_macro', 0):.4f}") # macro

            with st.expander("Show full metric values"):
                st.json(metrics)
        else:
            st.warning(
                "Metrics are not available because only the confusion_matrix.png was found. "
                "To display metrics without recomputing, export metrics.json and/or confusion_matrix.npy."
            )

        if report_text is not None:
            st.write("**Classification Report (Precision / Recall / F1):**")
            st.code(report_text)

        # Confusion matrix display: prefer PNG if present, else render heatmap from cm
        if cm_png_path is not None:
            st.write("**Confusion Matrix:**")
            st.image(cm_png_path, use_container_width=True)
        elif cm is not None:
            st.write("**Confusion Matrix:**")
            fig = plot_confusion_matrix_heatmap(cm, label_names)
            st.pyplot(fig)

    else:
        st.warning(
            "No saved metrics files found (metrics.json / classification_report.txt / confusion_matrix.*). "
            "You can compute metrics now, but it’s slower."
        )

        compute_now = st.checkbox("Compute metrics now (cached)", value=False)

        if compute_now:
            with st.spinner("Computing metrics on the full dataset..."):
                metrics2, report2, cm2 = compute_test_metrics_in_app()

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Accuracy", f"{metrics2.get('accuracy', 0):.4f}")
            c2.metric("Precision", f"{metrics2.get('precision_macro', 0):.4f}")      # macro
            c3.metric("Recall", f"{metrics2.get('recall_macro', 0):.4f}")            # macro
            c4.metric("F1-Score", f"{metrics2.get('f1_macro', 0):.4f}")              # macro
            c5.metric("Specificity", f"{metrics2.get('specificity_macro', 0):.4f}") # macro

            with st.expander("Show full metric values"):
                st.json(metrics2)

            st.write("**Classification Report (Precision / Recall / F1):**")
            st.code(report2)

            st.write("**Confusion Matrix:**")
            fig = plot_confusion_matrix_heatmap(cm2, label_names)
            st.pyplot(fig)

