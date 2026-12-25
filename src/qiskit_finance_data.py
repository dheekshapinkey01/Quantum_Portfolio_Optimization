
"""
Qiskit Finance Synthetic Market Data
Project 22: Quantum Multi-Objective Portfolio Optimization

Uses RandomDataProvider with the first validated seed (seed=3).
Saves prices, returns, expected returns, covariance and parameters.
"""

import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit_finance.data_providers import RandomDataProvider


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "qiskit_finance"

ASSETS = [
    "SYNTH_1",
    "SYNTH_2",
    "SYNTH_3",
    "SYNTH_4",
    "SYNTH_5",
    "SYNTH_6",
]

SEED = 3
TRADING_DAYS = 252

START_DATE = datetime.datetime(2024, 1, 1)
END_DATE = datetime.datetime(2024, 9, 9)


# --------------------------------------------------
# GENERATE DATA
# --------------------------------------------------

def generate_data():
    print("Generating Qiskit Finance synthetic data...")

    provider = RandomDataProvider(
        tickers=ASSETS,
        start=START_DATE,
        end=END_DATE,
        seed=SEED,
    )

    provider.run()

    prices_array = np.asarray(provider._data, dtype=float)

    # Validate dataset
    if prices_array.shape != (6, TRADING_DAYS):
        raise ValueError(
            f"Unexpected dataset shape: {prices_array.shape}"
        )

    if not np.isfinite(prices_array).all():
        raise ValueError("Dataset contains non-finite values.")

    if not (prices_array > 0).all():
        raise ValueError("Dataset contains zero or negative prices.")

    # Convert to observations x assets
    observation_labels = [
        f"Observation_{i:03d}"
        for i in range(1, TRADING_DAYS + 1)
    ]

    prices = pd.DataFrame(
        prices_array.T,
        index=observation_labels,
        columns=ASSETS,
    )

    # --------------------------------------------------
    # CALCULATE FINANCIAL DATA
    # --------------------------------------------------

    daily_returns = prices.pct_change().dropna()

    expected_returns = daily_returns.mean() * TRADING_DAYS

    covariance_matrix = (
        daily_returns.cov() * TRADING_DAYS
    )

    # Validate covariance matrix
    eigenvalues = np.linalg.eigvalsh(
        covariance_matrix.to_numpy()
    )

    if eigenvalues.min() < -1e-8:
        raise ValueError(
            "Covariance matrix is not positive semidefinite."
        )

    # --------------------------------------------------
    # SAVE DATASETS
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prices.to_csv(
        OUTPUT_DIR / "qiskit_finance_stock_prices.csv"
    )

    daily_returns.to_csv(
        OUTPUT_DIR / "qiskit_finance_daily_returns.csv"
    )

    expected_returns.to_frame(
        name="expected_return"
    ).to_csv(
        OUTPUT_DIR / "qiskit_finance_expected_returns.csv"
    )

    covariance_matrix.to_csv(
        OUTPUT_DIR / "qiskit_finance_covariance_matrix.csv"
    )

    parameters = {
        "provider": "Qiskit Finance RandomDataProvider",
        "seed": SEED,
        "assets": ASSETS,
        "number_of_assets": len(ASSETS),
        "price_observations": len(prices),
        "daily_return_observations": len(daily_returns),
        "start_date_argument": str(START_DATE.date()),
        "end_date_argument": str(END_DATE.date()),
        "minimum_price": float(prices_array.min()),
        "all_prices_positive": bool((prices_array > 0).all()),
        "covariance_minimum_eigenvalue": float(eigenvalues.min()),
        "seed_selection_method": (
            "First valid seed found in sequential scan from 0 to 99"
        ),
    }

    with open(
        OUTPUT_DIR / "qiskit_finance_parameters.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(parameters, file, indent=4)

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    print("\nQISKIT FINANCE DATA GENERATION SUCCESSFUL")
    print("-----------------------------------------")
    print("Seed:", SEED)
    print("Assets:", len(ASSETS))
    print("Price observations:", len(prices))
    print("Daily return observations:", len(daily_returns))
    print("Prices shape:", prices.shape)
    print("Returns shape:", daily_returns.shape)
    print("Expected returns shape:", expected_returns.shape)
    print("Covariance shape:", covariance_matrix.shape)
    print("Minimum price:", round(prices_array.min(), 6))
    print("Minimum covariance eigenvalue:", round(eigenvalues.min(), 10))
    print("All prices positive:", (prices_array > 0).all())
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    generate_data()
