"""Train all models, print a results table and save figures.

    python src/train.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

from shopper import evaluate, feature_names, load_data, models, split

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"


def main():
    FIG.mkdir(exist_ok=True)
    df = load_data()
    X_train, X_test, y_train, y_test = split(df)

    results, fitted = {}, {}
    for name, model in models().items():
        fitted[name] = model.fit(X_train, y_train)
        results[name] = evaluate(model, X_test, y_test)

    # Same models without PageValues: how much does one analytics metric carry?
    no_pv = {}
    for name in ["Logistic regression", "Random forest"]:
        m = models(drop=["PageValues"])[name].fit(X_train, y_train)
        no_pv[name] = evaluate(m, X_test, y_test)

    table = pd.DataFrame(results).T.round(3)
    print("\nTest set (20%, 2,466 sessions)\n")
    print(table.to_string())
    print("\nWithout PageValues\n")
    print(pd.DataFrame(no_pv).T.round(3).to_string())

    # Figure 1: precision-recall curves
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name in ["Logistic regression", "Decision tree", "Random forest"]:
        PrecisionRecallDisplay.from_estimator(fitted[name], X_test, y_test, ax=ax, name=name)
    ax.axhline(y_test.mean(), ls=":", c="grey", label=f"Random guess ({y_test.mean():.3f})")
    ax.set_title("Precision vs recall on test set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "pr_curves.png", dpi=150)
    plt.close(fig)

    # Figure 2: confusion matrix of the best model
    rf = fitted["Random forest"]
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay.from_estimator(
        rf, X_test, y_test, display_labels=["No purchase", "Purchase"], cmap="Blues", colorbar=False, ax=ax
    )
    ax.set_title("Random forest — test set")
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Figure 3: top 10 features of the random forest
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=feature_names(rf))
    top = imp.sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6, 4))
    top.plot.barh(ax=ax, color="#3b82f6")
    ax.set_title("What the random forest relies on (top 10)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(FIG / "feature_importance.png", dpi=150)
    plt.close(fig)

    out = {"test": results, "without_pagevalues": no_pv, "top_features": top[::-1].round(4).to_dict()}
    (ROOT / "results.json").write_text(json.dumps(out, indent=2))
    print("\nSaved results.json and figures/")


if __name__ == "__main__":
    main()
