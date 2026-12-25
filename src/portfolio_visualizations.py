"""
Project 22: Quantum Multi-Objective Portfolio Optimization

Portfolio visualization module:
1. Asset Correlation Heatmap
2. Optimal Portfolio Allocation

Supports:
- REAL market data
- GBM synthetic data
- Qiskit Finance synthetic data
"""

from pathlib import Path

import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.market_data import DATA_SOURCE


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_SOURCE = str(DATA_SOURCE).upper()

if DATA_SOURCE == "QISKIT_FINANCE":
    DATA_DIR = PROJECT_ROOT / "data" / "qiskit_finance"
    RETURNS_FILE = DATA_DIR / "qiskit_finance_daily_returns.csv"

elif DATA_SOURCE == "SYNTHETIC":
    DATA_DIR = PROJECT_ROOT / "data" / "synthetic"
    RETURNS_FILE = DATA_DIR / "synthetic_daily_returns.csv"

else:
    DATA_DIR = PROJECT_ROOT / "data"
    RETURNS_FILE = DATA_DIR / "daily_returns.csv"


OUTPUT_DIR = PROJECT_ROOT / "outputs" / DATA_SOURCE.lower()
RESULTS_DIR = OUTPUT_DIR / "results"
GRAPHS_DIR = OUTPUT_DIR / "graphs"

GRAPHS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# GRAPH 4: ASSET CORRELATION HEATMAP
# --------------------------------------------------

def generate_correlation_heatmap():

    print("\nGenerating Asset Correlation Heatmap...")

    if not RETURNS_FILE.exists():
        raise FileNotFoundError(
            f"Daily returns file not found: {RETURNS_FILE}"
        )

    returns = pd.read_csv(RETURNS_FILE)

    # Remove automatically saved index columns.
    returns = returns.loc[
        :,
        ~returns.columns.astype(str).str.startswith("Unnamed")
    ]

    # Keep numeric stock-return columns.
    numeric_returns = returns.select_dtypes(
        include=[np.number]
    )

    if numeric_returns.shape[1] < 2:
        raise ValueError(
            "At least two numeric stock columns are required."
        )

    if numeric_returns.isna().any().any():
        raise ValueError(
            "Daily returns contain missing values."
        )

    correlation_matrix = numeric_returns.corr()

    if not np.isfinite(correlation_matrix.to_numpy()).all():
        raise ValueError(
            "Correlation matrix contains invalid values."
        )

    print("\nAsset Correlation Matrix:")
    print(correlation_matrix.round(3))

    fig, ax = plt.subplots(figsize=(10, 8))

    image = ax.imshow(
        correlation_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(
        np.arange(len(correlation_matrix.columns))
    )

    ax.set_yticks(
        np.arange(len(correlation_matrix.index))
    )

    ax.set_xticklabels(
        correlation_matrix.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(
        correlation_matrix.index
    )

    # Display correlation values.
    for i in range(len(correlation_matrix.index)):
        for j in range(len(correlation_matrix.columns)):

            value = correlation_matrix.iloc[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="black"
            )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

    colorbar.set_label("Correlation Coefficient")

    ax.set_title(
        "Asset Correlation Heatmap",
        fontsize=15,
        fontweight="bold",
        pad=18
    )

    ax.set_xlabel("Assets")
    ax.set_ylabel("Assets")

    fig.tight_layout()

    output_file = (
        GRAPHS_DIR / "asset_correlation_heatmap.png"
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nAsset correlation heatmap saved:")
    print(output_file)

    return correlation_matrix


# --------------------------------------------------
# PORTFOLIO RESULT HELPERS
# --------------------------------------------------

def is_feasible_value(value):

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    return str(value).strip().lower() in {
        "true", "1", "yes"
    }


def parse_selected_stocks(value):

    if isinstance(value, (list, tuple, np.ndarray)):
        stocks = [str(stock).strip() for stock in value]

    else:
        text = str(value).strip()

        try:
            parsed = ast.literal_eval(text)

            if isinstance(parsed, (list, tuple, np.ndarray)):
                stocks = [
                    str(stock).strip()
                    for stock in parsed
                ]
            else:
                stocks = [
                    stock.strip()
                    for stock in text.split(",")
                    if stock.strip()
                ]

        except (ValueError, SyntaxError):
            stocks = [
                stock.strip()
                for stock in text.split(",")
                if stock.strip()
            ]

    return [stock for stock in stocks if stock]


def parse_selection_vector(value):

    if isinstance(value, (list, tuple, np.ndarray)):
        vector = np.asarray(value, dtype=int)

    else:
        text = str(value).strip()

        try:
            parsed = ast.literal_eval(text)

            if isinstance(parsed, (list, tuple, np.ndarray)):
                vector = np.asarray(parsed, dtype=int)
            else:
                vector = np.asarray(
                    [int(bit) for bit in text if bit in "01"],
                    dtype=int
                )

        except (ValueError, SyntaxError):
            vector = np.asarray(
                [int(bit) for bit in text if bit in "01"],
                dtype=int
            )

    if vector.size != 6:
        raise ValueError(
            f"Expected a 6-bit selection vector, found: {value}"
        )

    if not np.isin(vector, [0, 1]).all():
        raise ValueError(
            f"Selection vector must contain only 0 and 1: {value}"
        )

    return vector


def get_stocks_from_row(row, asset_names):

    if (
        "selected_stocks" in row.index
        and pd.notna(row["selected_stocks"])
    ):
        selected_stocks = parse_selected_stocks(
            row["selected_stocks"]
        )

    elif (
        "selection_vector" in row.index
        and pd.notna(row["selection_vector"])
    ):
        vector = parse_selection_vector(
            row["selection_vector"]
        )

        selected_stocks = [
            asset_names[i]
            for i, bit in enumerate(vector)
            if bit == 1
        ]

    else:
        raise ValueError(
            "Result row contains neither selected_stocks "
            "nor selection_vector."
        )

    if len(selected_stocks) != 3:
        raise ValueError(
            "Expected exactly 3 selected stocks, but found "
            f"{len(selected_stocks)}: {selected_stocks}"
        )

    unknown_stocks = [
        stock for stock in selected_stocks
        if stock not in asset_names
    ]

    if unknown_stocks:
        raise ValueError(
            f"Unknown assets in selected portfolio: {unknown_stocks}"
        )

    return selected_stocks


def choose_row(results, preferred_simulation=None):

    if results.empty:
        return None

    if "is_feasible" in results.columns:
        results = results[
            results["is_feasible"].apply(is_feasible_value)
        ]

    if results.empty:
        return None

    if "risk_weight" in results.columns:
        risk_weights = pd.to_numeric(
            results["risk_weight"],
            errors="coerce"
        )

        results = results[
            np.isclose(risk_weights, 0.5, equal_nan=False)
        ]

    if results.empty:
        return None

    if preferred_simulation and "simulation_type" in results.columns:

        matching = results[
            results["simulation_type"]
            .astype(str)
            .str.lower()
            .str.contains(preferred_simulation.lower(), na=False)
        ]

        if not matching.empty:
            return matching.iloc[0]

    return results.iloc[0]


# --------------------------------------------------
# SELECT PORTFOLIO FOR ALLOCATION GRAPH
# --------------------------------------------------

def get_selected_portfolio():

    asset_names = list(
        pd.read_csv(RETURNS_FILE, nrows=0).columns
    )

    asset_names = [
        name for name in asset_names
        if not str(name).startswith("Unnamed")
    ]

    selected_row = None

    # First preference: statevector QAOA at risk weight 0.5.
    comparison_file = (
        RESULTS_DIR / "quantum_comparison_results.csv"
    )

    if comparison_file.exists():

        results = pd.read_csv(comparison_file)

        selected_row = choose_row(
            results,
            preferred_simulation="statevector"
        )

    # Second preference: classical exact result at risk weight 0.5.
    if selected_row is None:

        classical_file = (
            RESULTS_DIR / "classical_optimal_results.csv"
        )

        if classical_file.exists():

            classical_results = pd.read_csv(classical_file)

            selected_row = choose_row(
                classical_results
            )

    # Third preference: exact classical Pareto frontier.
    if selected_row is None:

        pareto_file = (
            RESULTS_DIR / "pareto_frontier.csv"
        )

        if pareto_file.exists():

            pareto_results = pd.read_csv(pareto_file)

            selected_row = choose_row(
                pareto_results
            )

    if selected_row is None:
        raise FileNotFoundError(
            "No suitable portfolio result was found. "
            "Run the main experiment pipeline first and check "
            f"the results folder: {RESULTS_DIR}"
        )

    selected_stocks = get_stocks_from_row(
        selected_row,
        asset_names
    )

    print("\nSelected Portfolio:")
    for stock in selected_stocks:
        print(f"- {stock}")

    return selected_stocks


# --------------------------------------------------
# GRAPH 5: OPTIMAL PORTFOLIO ALLOCATION
# --------------------------------------------------

def generate_portfolio_allocation():

    print("\nGenerating Optimal Portfolio Allocation...")

    selected_stocks = get_selected_portfolio()

    # The QUBO model selects assets; it does not optimize
    # the capital weights assigned to those assets.
    # Equal allocation is therefore an explicit assumption.

    allocation_percentage = (
        100 / len(selected_stocks)
    )

    allocation = pd.DataFrame({
        "Stock": selected_stocks,
        "Allocation": [
            allocation_percentage
        ] * len(selected_stocks)
    })

    print("\nPortfolio Allocation:")
    print(allocation.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 7))

    wedges, texts, autotexts = ax.pie(
        allocation["Allocation"],
        labels=allocation["Stock"],
        autopct="%1.2f%%",
        startangle=90,
        counterclock=False,
        pctdistance=0.75,
        wedgeprops={
            "width": 0.42,
            "edgecolor": "white",
            "linewidth": 2
        }
    )

    for text in texts:
        text.set_fontsize(11)

    for text in autotexts:
        text.set_fontsize(10)
        text.set_fontweight("bold")

    ax.set_title(
        "Optimal Portfolio Allocation",
        fontsize=15,
        fontweight="bold",
        pad=20
    )

    ax.text(
        0,
        0,
        "Portfolio\nAllocation",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold"
    )

    fig.text(
        0.5,
        0.02,
        "Equal-weight allocation assumption: "
        "the QUBO model selects assets, not capital weights.",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(
        rect=[0, 0.06, 1, 1]
    )

    output_file = (
        GRAPHS_DIR / "optimal_portfolio_allocation.png"
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nOptimal portfolio allocation graph saved:")
    print(output_file)

    return allocation


# --------------------------------------------------
# GENERATE PROJECT PORTFOLIO GRAPHS
# --------------------------------------------------

def generate_portfolio_visualizations():

    print("\n" + "=" * 60)
    print("PROJECT 22: PORTFOLIO VISUALIZATION")
    print("=" * 60)

    print(f"\nData source: {DATA_SOURCE}")
    print(f"Output directory: {OUTPUT_DIR}")

    generate_correlation_heatmap()

    generate_portfolio_allocation()

    print("\n" + "=" * 60)
    print("PORTFOLIO GRAPHS GENERATED SUCCESSFULLY")
    print("=" * 60)


# --------------------------------------------------
# MODULE EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    generate_portfolio_visualizations()