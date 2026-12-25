
"""
Pareto Analyzer
Project 22: Quantum Multi-Objective Portfolio Optimization

Performs:
1. Exact classical enumeration of all binary portfolios.
2. Feasibility validation.
3. Annualized return, variance, volatility and Sharpe ratio.
4. Exact Pareto frontier identification.
5. Maximum-Sharpe portfolio identification.
6. Two-objective hypervolume calculation.
7. Result storage and visualization.

Supports REAL, SYNTHETIC and QISKIT_FINANCE datasets.

Objectives:
- Minimize portfolio volatility.
- Maximize expected portfolio return.
"""

from pathlib import Path
from itertools import product
from math import comb

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.market_data import DATA_SOURCE


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_ROOT = PROJECT_DIR / "outputs"

if DATA_SOURCE == "QISKIT_FINANCE":
    OUTPUT_DIR = OUTPUT_ROOT / "qiskit_finance"
    MARKET_DATA_DIR = DATA_DIR / "qiskit_finance"
    EXPECTED_RETURNS_FILE = "qiskit_finance_expected_returns.csv"
    COVARIANCE_FILE = "qiskit_finance_covariance_matrix.csv"

elif DATA_SOURCE == "SYNTHETIC":
    OUTPUT_DIR = OUTPUT_ROOT / "synthetic"
    MARKET_DATA_DIR = DATA_DIR / "synthetic"
    EXPECTED_RETURNS_FILE = "synthetic_expected_returns.csv"
    COVARIANCE_FILE = "synthetic_covariance_matrix.csv"

else:
    OUTPUT_DIR = OUTPUT_ROOT
    MARKET_DATA_DIR = DATA_DIR
    EXPECTED_RETURNS_FILE = "expected_returns.csv"
    COVARIANCE_FILE = "covariance_matrix.csv"

GRAPH_DIR = OUTPUT_DIR / "graphs"
RESULT_DIR = OUTPUT_DIR / "results"

TARGET_STOCKS = 3
RISK_FREE_RATE = 0.02


# =========================================================
# LOAD MARKET DATA
# =========================================================

def load_market_data():

    returns_path = MARKET_DATA_DIR / EXPECTED_RETURNS_FILE
    covariance_path = MARKET_DATA_DIR / COVARIANCE_FILE

    if not returns_path.exists():
        raise FileNotFoundError(returns_path)

    if not covariance_path.exists():
        raise FileNotFoundError(covariance_path)

    returns_df = pd.read_csv(returns_path, index_col=0)
    covariance_df = pd.read_csv(covariance_path, index_col=0)

    returns_df.index = returns_df.index.astype(str)
    covariance_df.index = covariance_df.index.astype(str)
    covariance_df.columns = covariance_df.columns.astype(str)

    returns_df = returns_df.loc[
        :,
        ~returns_df.columns.astype(str).str.startswith("Unnamed")
    ]

    covariance_df = covariance_df.loc[
        :,
        ~covariance_df.columns.astype(str).str.startswith("Unnamed")
    ]

    numeric_columns = returns_df.select_dtypes(include=[np.number])

    if numeric_columns.empty:
        raise ValueError("No numeric expected-return column found.")

    if "expected_return" in returns_df.columns:
        expected_returns = pd.to_numeric(
            returns_df["expected_return"],
            errors="coerce"
        )
    elif "Expected_Return" in returns_df.columns:
        expected_returns = pd.to_numeric(
            returns_df["Expected_Return"],
            errors="coerce"
        )
    else:
        expected_returns = numeric_columns.iloc[:, 0]

    stock_names = list(covariance_df.index)

    expected_returns = expected_returns.reindex(stock_names)

    covariance_df = covariance_df.reindex(
        index=stock_names,
        columns=stock_names
    ).apply(pd.to_numeric, errors="coerce")

    if expected_returns.isna().any():
        raise ValueError("Expected returns do not match covariance matrix.")

    if covariance_df.isna().any().any():
        raise ValueError("Covariance matrix contains missing values.")

    returns = expected_returns.to_numpy(dtype=float)
    covariance = covariance_df.to_numpy(dtype=float)

    if not np.isfinite(returns).all():
        raise ValueError("Invalid expected returns.")

    if not np.isfinite(covariance).all():
        raise ValueError("Invalid covariance values.")

    if not np.allclose(covariance, covariance.T, atol=1e-8):
        raise ValueError("Covariance matrix is not symmetric.")

    if np.linalg.eigvalsh(covariance).min() < -1e-8:
        raise ValueError("Covariance matrix is not positive semidefinite.")

    return stock_names, returns, covariance


# =========================================================
# PORTFOLIO METRICS
# =========================================================

def calculate_portfolio_metrics(
    selection,
    expected_returns,
    covariance_matrix
):

    selection = np.asarray(selection, dtype=int)
    returns = np.asarray(expected_returns, dtype=float)
    covariance = np.asarray(covariance_matrix, dtype=float)

    portfolio_return = float(selection @ returns)

    portfolio_variance = float(
        selection @ covariance @ selection
    )

    if portfolio_variance < -1e-10:
        raise ValueError("Portfolio variance is negative.")

    portfolio_variance = max(portfolio_variance, 0.0)

    portfolio_volatility = float(np.sqrt(portfolio_variance))

    if portfolio_volatility > 0:
        sharpe_ratio = (
            portfolio_return - RISK_FREE_RATE
        ) / portfolio_volatility
    else:
        sharpe_ratio = np.nan

    return {
        "expected_return": portfolio_return,
        "risk": portfolio_variance,
        "volatility": portfolio_volatility,
        "sharpe_ratio": (
            float(sharpe_ratio)
            if np.isfinite(sharpe_ratio)
            else np.nan
        )
    }


# =========================================================
# EXACT CLASSICAL ENUMERATION
# =========================================================

def enumerate_all_portfolios(
    stock_names,
    expected_returns,
    covariance_matrix
):

    number_of_stocks = len(stock_names)

    if TARGET_STOCKS > number_of_stocks:
        raise ValueError("Target selection exceeds available assets.")

    results = []

    for selection_tuple in product(
        [0, 1],
        repeat=number_of_stocks
    ):

        selection = np.asarray(selection_tuple, dtype=int)
        selected_count = int(selection.sum())

        metrics = calculate_portfolio_metrics(
            selection,
            expected_returns,
            covariance_matrix
        )

        selected_stocks = [
            stock_names[i]
            for i in range(number_of_stocks)
            if selection[i] == 1
        ]

        results.append({
            "bitstring": "".join(map(str, selection)),
            "selection": selection.tolist(),
            "selected_stocks": ", ".join(selected_stocks),
            "number_selected": selected_count,
            "feasible": selected_count == TARGET_STOCKS,
            **metrics
        })

    all_portfolios = pd.DataFrame(results)

    feasible_portfolios = all_portfolios[
        all_portfolios["feasible"]
    ].copy().reset_index(drop=True)

    expected_feasible = comb(number_of_stocks, TARGET_STOCKS)

    if len(feasible_portfolios) != expected_feasible:
        raise RuntimeError("Feasible enumeration count is incorrect.")

    return all_portfolios, feasible_portfolios


# =========================================================
# PARETO FRONTIER IDENTIFICATION
# =========================================================

def identify_pareto_frontier(results):

    """
    Minimize volatility and maximize expected return.

    A portfolio is dominated if another portfolio has:
    - Equal or higher expected return.
    - Equal or lower volatility.
    - At least one strictly better objective.
    """

    df = pd.DataFrame(results).copy()

    required = ["expected_return", "volatility"]

    if not set(required).issubset(df.columns):
        raise ValueError("Pareto input is missing required columns.")

    df = df.dropna(subset=required).reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid portfolio results.")

    if not np.isfinite(
        df[required].to_numpy(dtype=float)
    ).all():
        raise ValueError("Pareto input contains non-finite metrics.")

    returns = df["expected_return"].to_numpy(dtype=float)
    volatilities = df["volatility"].to_numpy(dtype=float)

    pareto_mask = np.ones(len(df), dtype=bool)

    for i in range(len(df)):

        dominates = (
            (returns >= returns[i])
            & (volatilities <= volatilities[i])
            & (
                (returns > returns[i])
                | (volatilities < volatilities[i])
            )
        )

        dominates[i] = False

        if dominates.any():
            pareto_mask[i] = False

    frontier = df[pareto_mask].copy()

    frontier = frontier.drop_duplicates(
        subset=["volatility", "expected_return"]
    )

    frontier = frontier.sort_values(
        "volatility"
    ).reset_index(drop=True)

    return frontier


# =========================================================
# MAXIMUM SHARPE PORTFOLIO
# =========================================================

def find_maximum_sharpe_portfolio(feasible_portfolios):

    valid = feasible_portfolios.dropna(
        subset=["sharpe_ratio"]
    )

    if valid.empty:
        raise ValueError("No valid Sharpe ratios available.")

    return valid.loc[valid["sharpe_ratio"].idxmax()]


# =========================================================
# COMMON HYPERVOLUME REFERENCE POINT
# =========================================================

def calculate_reference_point(feasible_portfolios):

    """
    One shared reference point for all methods.

    Volatility is minimized.
    Return is maximized.
    """

    data = pd.DataFrame(feasible_portfolios).dropna(
        subset=["volatility", "expected_return"]
    )

    if data.empty:
        raise ValueError("No feasible data for reference point.")

    minimum_return = float(data["expected_return"].min())
    maximum_volatility = float(data["volatility"].max())

    maximum_return = float(data["expected_return"].max())

    return_range = maximum_return - minimum_return

    reference_volatility = (
        maximum_volatility
        + max(abs(maximum_volatility) * 0.10, 0.001)
    )

    reference_return = (
        minimum_return
        - max(abs(return_range) * 0.10, 0.001)
    )

    return {
        "reference_volatility": reference_volatility,
        "reference_return": reference_return
    }


# =========================================================
# TWO-OBJECTIVE HYPERVOLUME
# =========================================================

def calculate_hypervolume(
    frontier,
    feasible_portfolios=None,
    reference_point=None
):

    """
    Calculate the exact 2D dominated hypervolume.

    Objective directions:
    - Minimize volatility.
    - Maximize expected return.

    The reference point must be worse than every point.
    """

    frontier = pd.DataFrame(frontier).dropna(
        subset=["volatility", "expected_return"]
    )

    if frontier.empty:
        raise ValueError("Empty Pareto frontier.")

    if reference_point is None:

        if feasible_portfolios is None:
            raise ValueError(
                "Provide a common reference point or feasible portfolios."
            )

        reference_point = calculate_reference_point(
            feasible_portfolios
        )

    reference_volatility = float(
        reference_point["reference_volatility"]
    )

    reference_return = float(
        reference_point["reference_return"]
    )

    if not np.isfinite(
        [reference_volatility, reference_return]
    ).all():
        raise ValueError("Invalid hypervolume reference point.")

    points = frontier[
        ["volatility", "expected_return"]
    ].to_numpy(dtype=float)

    if not np.isfinite(points).all():
        raise ValueError("Frontier contains non-finite values.")

    if (
        np.any(points[:, 0] >= reference_volatility)
        or np.any(points[:, 1] <= reference_return)
    ):
        raise ValueError(
            "Reference point does not dominate every frontier point."
        )

    # Keep only the best return for each volatility.
    grouped = {}

    for volatility, expected_return in points:

        grouped[volatility] = max(
            grouped.get(volatility, -np.inf),
            expected_return
        )

    # Sort from lowest to highest volatility.
    points = sorted(grouped.items())

    hypervolume = 0.0
    best_return = reference_return

    for i, (volatility, expected_return) in enumerate(points):

        best_return = max(best_return, expected_return)

        next_volatility = (
            points[i + 1][0]
            if i + 1 < len(points)
            else reference_volatility
        )

        width = next_volatility - volatility
        height = best_return - reference_return

        if width < -1e-12:
            raise ValueError("Invalid hypervolume point ordering.")

        hypervolume += max(width, 0.0) * max(height, 0.0)

    return {
        "hypervolume": float(hypervolume),
        "reference_volatility": reference_volatility,
        "reference_return": reference_return
    }


# =========================================================
# SAVE RESULTS
# =========================================================

def save_pareto_results(
    all_portfolios,
    feasible_portfolios,
    frontier,
    maximum_sharpe,
    hypervolume_results
):

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    all_portfolios.to_csv(
        RESULT_DIR / "all_classical_portfolios.csv",
        index=False
    )

    feasible_portfolios.to_csv(
        RESULT_DIR / "feasible_classical_portfolios.csv",
        index=False
    )

    frontier.to_csv(
        RESULT_DIR / "pareto_frontier.csv",
        index=False
    )

    pd.DataFrame([maximum_sharpe]).to_csv(
        RESULT_DIR / "maximum_sharpe_portfolio.csv",
        index=False
    )

    pd.DataFrame([hypervolume_results]).to_csv(
        RESULT_DIR / "hypervolume_results.csv",
        index=False
    )

    print("\nClassical Pareto results saved to:")
    print(RESULT_DIR)


# =========================================================
# PARETO FRONTIER VISUALIZATION
# =========================================================

def plot_pareto_frontier(
    feasible_portfolios,
    frontier,
    maximum_sharpe
):

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.scatter(
        feasible_portfolios["volatility"],
        feasible_portfolios["expected_return"],
        alpha=0.65,
        label="All Feasible Portfolios"
    )

    ax.plot(
        frontier["volatility"],
        frontier["expected_return"],
        marker="o",
        linewidth=2,
        label="Exact Classical Pareto Frontier"
    )

    ax.scatter(
        maximum_sharpe["volatility"],
        maximum_sharpe["expected_return"],
        marker="*",
        s=250,
        label="Maximum Sharpe Portfolio"
    )

    ax.annotate(
        f"Max Sharpe = {maximum_sharpe['sharpe_ratio']:.3f}",
        (
            maximum_sharpe["volatility"],
            maximum_sharpe["expected_return"]
        ),
        xytext=(10, 12),
        textcoords="offset points"
    )

    ax.set_xlabel("Annualized Portfolio Volatility")
    ax.set_ylabel("Expected Annual Return")
    ax.set_title("Exact Classical Portfolio Risk-Return Frontier")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    graph_path = GRAPH_DIR / "pareto_frontier.png"

    fig.savefig(
        graph_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nPareto graph saved:", graph_path)


# =========================================================
# MAIN ANALYSIS INTERFACE
# =========================================================

def analyze_pareto_frontier(results=None):

    stock_names, expected_returns, covariance_matrix = load_market_data()

    all_portfolios, feasible_portfolios = enumerate_all_portfolios(
        stock_names,
        expected_returns,
        covariance_matrix
    )

    frontier = identify_pareto_frontier(
        feasible_portfolios
    )

    maximum_sharpe = find_maximum_sharpe_portfolio(
        feasible_portfolios
    )

    reference_point = calculate_reference_point(
        feasible_portfolios
    )

    hypervolume_results = calculate_hypervolume(
        frontier,
        reference_point=reference_point
    )

    save_pareto_results(
        all_portfolios,
        feasible_portfolios,
        frontier,
        maximum_sharpe,
        hypervolume_results
    )

    plot_pareto_frontier(
        feasible_portfolios,
        frontier,
        maximum_sharpe
    )

    print("\n" + "=" * 60)
    print("EXACT CLASSICAL PORTFOLIO ANALYSIS")
    print("=" * 60)

    print("Data source:", DATA_SOURCE)
    print("Assets:", len(stock_names))
    print("All binary combinations:", len(all_portfolios))
    print("Feasible portfolios:", len(feasible_portfolios))
    print(
        "Expected feasible portfolios:",
        comb(len(stock_names), TARGET_STOCKS)
    )
    print("Pareto frontier portfolios:", len(frontier))

    print("\nMAXIMUM SHARPE PORTFOLIO")
    print("Bitstring:", maximum_sharpe["bitstring"])
    print("Selected stocks:", maximum_sharpe["selected_stocks"])
    print("Expected return:", f"{maximum_sharpe['expected_return']:.6f}")
    print("Volatility:", f"{maximum_sharpe['volatility']:.6f}")
    print("Sharpe ratio:", f"{maximum_sharpe['sharpe_ratio']:.6f}")

    print("\nCOMMON HYPERVOLUME REFERENCE POINT")
    print(reference_point)

    print("\nCLASSICAL HYPERVOLUME")
    print(hypervolume_results)

    print("\nEXACT PARETO FRONTIER")

    print(
        frontier[
            [
                "bitstring",
                "selected_stocks",
                "expected_return",
                "volatility",
                "sharpe_ratio"
            ]
        ].to_string(index=False)
    )

    return frontier


# =========================================================
# EXECUTION
# =========================================================

if __name__ == "__main__":

    print("Starting exact classical Pareto analysis...")

    analyze_pareto_frontier()
