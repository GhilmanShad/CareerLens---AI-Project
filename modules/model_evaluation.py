"""Display the saved evaluation of the frozen V6 experience classifier."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def load_evaluation_reports(directory=REPORTS_DIR):
    with (directory / "v6_test.json").open(encoding="utf-8") as file:
        test = json.load(file)
    with (directory / "v6_validation.json").open(encoding="utf-8") as file:
        validation = json.load(file)["selected"]["validation"]
    return test, validation


def render_model_evaluation():
    st.header("Linear SVM V6 — Final evaluation")
    st.caption("Saved evaluation results for the selected experience-level classifier. No retraining or dataset upload is required.")
    try:
        test, validation = load_evaluation_reports()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Unable to load the saved evaluation reports: {exc}")
        return

    metrics = test["metrics"]
    columns = st.columns(4)
    for column, (label, key) in zip(columns, [
        ("Test accuracy", "accuracy"), ("Macro precision", "macro_precision"),
        ("Macro recall", "macro_recall"), ("Macro F1-score", "macro_f1"),
    ]):
        column.metric(label, f"{metrics[key]:.2%}")
    st.info("The held-out test partition was evaluated in earlier experiments. These are saved retest results, not a fresh external evaluation.")

    st.subheader("Dataset split")
    counts = st.columns(4)
    for column, (label, key) in zip(counts, [
        ("Original training", "training_original"), ("Supplementary training", "training_supplement"),
        ("Validation records", "validation_records"), ("Test records", "test_records"),
    ]):
        column.metric(label, f"{test[key]:,}")

    st.subheader("Validation vs. held-out retest")
    labels = {"accuracy": "Accuracy", "macro_precision": "Macro precision", "macro_recall": "Macro recall",
              "macro_f1": "Macro F1-score", "weighted_f1": "Weighted F1-score", "associate_recall": "Associate recall"}
    comparison = pd.DataFrame([
        {"Metric": label, "Validation": f"{validation[key]:.2%}", "Held-out retest": f"{metrics[key]:.2%}"}
        for key, label in labels.items()
    ])
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    st.caption("Macro metrics give each class equal weight; weighted F1 accounts for the number of test records in each class.")

    classes = test["classes"]
    report = test["classification_report"]
    performance = pd.DataFrame([
        {"Experience level": label, "Precision (%)": 100 * report[label]["precision"],
         "Recall (%)": 100 * report[label]["recall"], "F1-score (%)": 100 * report[label]["f1-score"],
         "Support": int(report[label]["support"])} for label in classes
    ])
    st.subheader("Class-wise test performance")
    st.dataframe(performance.round(2), hide_index=True, use_container_width=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(classes))
    for offset, name in zip((-0.25, 0, 0.25), ("Precision (%)", "Recall (%)", "F1-score (%)")):
        ax.bar(x + offset, performance[name], width=0.25, label=name)
    ax.set_xticks(x, classes, rotation=25, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Confusion matrix — held-out retest")
    matrix = np.asarray(test["confusion_matrix"], dtype=int)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    heatmap = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(heatmap, ax=ax, label="Number of records")
    ax.set_xticks(x, classes, rotation=35, ha="right")
    ax.set_yticks(x, classes)
    ax.set_xlabel("Predicted experience level")
    ax.set_ylabel("Actual experience level")
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            ax.text(j, i, f"{count:,}", ha="center", va="center",
                    color="white" if count > matrix.max() / 2 else "black", fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"Correct predictions: {np.trace(matrix):,} / {test['test_records']:,}. Diagonal cells are correct classifications; off-diagonal cells are errors.")
    st.caption("Sources: reports/v6_test.json and reports/v6_validation.json.")
