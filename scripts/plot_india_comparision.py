
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# Resolve paths relative to the project root
ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "experiments" / "india_tier3_comparison.csv"
OUTPUT_PATH = ROOT / "experiments" / "india_tier3_comparison.png"


def main():
    df = pd.read_csv(CSV_PATH)

    methods = df["method"].drop_duplicates().tolist()

    # Separate nominal and validation-tuned results
    nominal = (
        df[df["rule"] == "nominal"]
        .set_index("method")
        .reindex(methods)
    )

    tuned = (
        df[df["rule"] == "val-tuned"]
        .set_index("method")
        .reindex(methods)
    )

    x = np.arange(len(methods))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(16, 7),
        gridspec_kw={"width_ratios": [1.5, 1]}
    )

    # --------------------------------------------------
    # Graph 1: PSS comparison with confidence intervals
    # --------------------------------------------------

    for offset, data, label in [
        (-width / 2, nominal, "Nominal"),
        (width / 2, tuned, "Validation-tuned"),
    ]:
        values = data["pss"].to_numpy(dtype=float)
        lower = data["pss_lo"].to_numpy(dtype=float)
        upper = data["pss_hi"].to_numpy(dtype=float)

        # Asymmetric confidence interval errors
        errors = np.vstack([
            values - lower,
            upper - values
        ])

        ax1.bar(
            x + offset,
            values,
            width,
            label=label,
            yerr=errors,
            capsize=4,
            error_kw={"elinewidth": 1.2}
        )

    ax1.set_title("PSS Comparison Across Models", fontsize=14)
    ax1.set_ylabel("Peirce Skill Score (PSS)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=30, ha="right")
    ax1.set_ylim(0, 1.05)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # --------------------------------------------------
    # Graph 2: MAE comparison
    # --------------------------------------------------

    mae_data = tuned["mae"].dropna()

    mae_methods = mae_data.index.tolist()
    mae_values = mae_data.to_numpy(dtype=float)

    bars = ax2.bar(mae_methods, mae_values)

    ax2.set_title("Temperature Prediction Error", fontsize=14)
    ax2.set_ylabel("Mean Absolute Error (°C)")
    ax2.set_xticks(range(len(mae_methods)))
    ax2.set_xticklabels(mae_methods, rotation=30, ha="right")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    # Display MAE values above bars
    for bar, value in zip(bars, mae_values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    fig.suptitle(
        "India Tier-3 Frost Prediction: Model Comparison",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    print(f"Graph saved to: {OUTPUT_PATH}")

    plt.show()


if __name__ == "__main__":
    main()
