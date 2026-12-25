import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

csv_path = Path("outputs/qiskit_finance/results/classical_optimal_results.csv")
output_path = Path("outputs/qiskit_finance/graphs/portfolio_composition_by_risk_weight.png")

df = pd.read_csv(csv_path)
df = df.sort_values("risk_weight")

assets = sorted({
    asset.strip()
    for stocks in df["selected_stocks"]
    for asset in stocks.split(",")
})

if len(df) != 11:
    raise ValueError(f"Expected 11 risk weights, found {len(df)}")

matrix = np.zeros((len(assets), len(df)), dtype=int)

for j, (_, row) in enumerate(df.iterrows()):
    selected = [x.strip() for x in row["selected_stocks"].split(",")]
    if len(selected) != 3:
        raise ValueError(f"Risk weight {row['risk_weight']} does not select exactly 3 assets")
    for asset in selected:
        matrix[assets.index(asset), j] = 1

fig, ax = plt.subplots(figsize=(13, 6))
im = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0, vmax=1)

ax.set_xticks(range(len(df)))
ax.set_xticklabels([f"{w:.1f}" for w in df["risk_weight"]])
ax.set_yticks(range(len(assets)))
ax.set_yticklabels(assets)

ax.set_xlabel("Risk Preference (w)")
ax.set_ylabel("Assets")
ax.set_title("Portfolio Asset Selection Across All 11 Risk Preferences")

for i in range(len(assets)):
    for j in range(len(df)):
        ax.text(j, i, "Selected" if matrix[i, j] else "-",
                ha="center", va="center",
                color="white" if matrix[i, j] else "black", fontsize=8)

ax.set_xticks(np.arange(-0.5, len(df), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(assets), 1), minor=True)
ax.grid(which="minor", color="gray", linewidth=0.5)
ax.tick_params(which="minor", bottom=False, left=False)

plt.tight_layout()
output_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"SUCCESS: {output_path}")
print("Verified: 11 risk weights, exactly 3 selected assets at each weight.")
