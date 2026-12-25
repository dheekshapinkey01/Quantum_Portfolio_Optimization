
"""
Synthetic Market Data Generator
Project 22: Quantum Multi-Objective Portfolio Optimization

Generates a reproducible six-asset synthetic dataset
using Correlated Geometric Brownian Motion (GBM).

Dataset:
- 6 synthetic assets
- 252 price observations
- 251 daily return observations
- Fixed random seed
- Correlated asset returns
- Annualized expected returns
- Annualized covariance matrix
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

NUMBER_OF_ASSETS = 6
TRADING_DAYS = 252
RANDOM_SEED = 42
INITIAL_PRICE = 100.0
TRADING_DAYS_PER_YEAR = 252

ASSETS = [
    "SYNTH_1",
    "SYNTH_2",
    "SYNTH_3",
    "SYNTH_4",
    "SYNTH_5",
    "SYNTH_6"
]

# Annualized simulation parameters.
# These are assumptions, not historical market estimates.

ANNUAL_DRIFTS = np.array([
    0.08, 0.10, 0.12, 0.07, 0.09, 0.11
])

ANNUAL_VOLATILITIES = np.array([
    0.15, 0.18, 0.20, 0.16, 0.17, 0.19
])

# Correlation structure between the six assets.
CORRELATION_MATRIX = np.array([
    [1.00, 0.35, 0.25, 0.20, 0.15, 0.30],
    [0.35, 1.00, 0.40, 0.25, 0.20, 0.30],
    [0.25, 0.40, 1.00, 0.30, 0.25, 0.35],
    [0.20, 0.25, 0.30, 1.00, 0.45, 0.20],
    [0.15, 0.20, 0.25, 0.45, 1.00, 0.25],
    [0.30, 0.30, 0.35, 0.20, 0.25, 1.00]
])

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "synthetic"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. VALIDATE SIMULATION PARAMETERS
# --------------------------------------------------

def validate_parameters():

    if len(ANNUAL_DRIFTS) != NUMBER_OF_ASSETS:
        raise ValueError("Incorrect number of drift values.")

    if len(ANNUAL_VOLATILITIES) != NUMBER_OF_ASSETS:
        raise ValueError("Incorrect number of volatility values.")

    if np.any(ANNUAL_VOLATILITIES <= 0):
        raise ValueError("Volatilities must be positive.")

    if CORRELATION_MATRIX.shape != (
        NUMBER_OF_ASSETS,
        NUMBER_OF_ASSETS
    ):
        raise ValueError("Invalid correlation matrix shape.")

    if not np.allclose(
        CORRELATION_MATRIX,
        CORRELATION_MATRIX.T
    ):
        raise ValueError("Correlation matrix must be symmetric.")

    if not np.allclose(
        np.diag(CORRELATION_MATRIX),
        1.0
    ):
        raise ValueError("Correlation diagonal must equal one.")

    eigenvalues = np.linalg.eigvalsh(CORRELATION_MATRIX)

    if eigenvalues.min() < -1e-10:
        raise ValueError("Correlation matrix must be positive semidefinite.")


# --------------------------------------------------
# 3. GENERATE CORRELATED SYNTHETIC PRICES
# --------------------------------------------------

def generate_synthetic_prices():

    validate_parameters()

    rng = np.random.default_rng(RANDOM_SEED)

    # Cholesky factor creates correlated random shocks.
    cholesky_matrix = np.linalg.cholesky(
        CORRELATION_MATRIX
    )

    daily_drift = (
        ANNUAL_DRIFTS - 0.5 * ANNUAL_VOLATILITIES ** 2
    ) / TRADING_DAYS_PER_YEAR

    daily_volatility = (
        ANNUAL_VOLATILITIES
        / np.sqrt(TRADING_DAYS_PER_YEAR)
    )

    independent_shocks = rng.standard_normal(
        (TRADING_DAYS - 1, NUMBER_OF_ASSETS)
    )

    correlated_shocks = (
        independent_shocks @ cholesky_matrix.T
    )

    daily_log_returns = (
        daily_drift
        + daily_volatility * correlated_shocks
    )

    # Start every asset at the same initial price.
    prices = np.zeros(
        (TRADING_DAYS, NUMBER_OF_ASSETS)
    )

    prices[0] = INITIAL_PRICE

    # Geometric Brownian Motion price evolution.
    for day in range(1, TRADING_DAYS):

        prices[day] = (
            prices[day - 1]
            * np.exp(daily_log_returns[day - 1])
        )

    if not np.isfinite(prices).all():
        raise ValueError("Generated prices contain invalid values.")

    if np.any(prices <= 0):
        raise ValueError("Generated prices must be positive.")

    dates = pd.bdate_range(
        start=datetime(2024, 1, 1),
        periods=TRADING_DAYS
    )

    price_dataframe = pd.DataFrame(
        prices,
        index=dates,
        columns=ASSETS
    )

    price_dataframe.index.name = "Date"

    return price_dataframe


# --------------------------------------------------
# 4. CALCULATE DAILY RETURNS
# --------------------------------------------------

def calculate_daily_returns(prices):

    returns = prices.pct_change().dropna()

    if len(returns) != TRADING_DAYS - 1:
        raise ValueError("Unexpected number of return observations.")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Daily returns contain invalid values.")

    return returns


# --------------------------------------------------
# 5. CALCULATE ANNUALIZED EXPECTED RETURNS
# --------------------------------------------------

def calculate_expected_returns(returns):

    expected_returns = (
        returns.mean() * TRADING_DAYS_PER_YEAR
    )

    return expected_returns


# --------------------------------------------------
# 6. CALCULATE ANNUALIZED COVARIANCE
# --------------------------------------------------

def calculate_covariance_matrix(returns):

    covariance_matrix = (
        returns.cov() * TRADING_DAYS_PER_YEAR
    )

    values = covariance_matrix.to_numpy()

    if not np.allclose(values, values.T):
        raise ValueError("Covariance matrix is not symmetric.")

    eigenvalues = np.linalg.eigvalsh(values)

    if eigenvalues.min() < -1e-8:
        raise ValueError("Covariance matrix is not positive semidefinite.")

    return covariance_matrix


# --------------------------------------------------
# 7. SAVE SIMULATION PARAMETERS
# --------------------------------------------------

def save_simulation_parameters():

    parameters = {
        "Parameter": [
            "Simulation_Model",
            "Random_Seed",
            "Number_of_Assets",
            "Price_Observations",
            "Initial_Price",
            "Annual_Drift",
            "Annual_Volatility",
            "Correlation_Matrix"
        ],
        "Value": [
            "Correlated Geometric Brownian Motion",
            RANDOM_SEED,
            NUMBER_OF_ASSETS,
            TRADING_DAYS,
            INITIAL_PRICE,
            ANNUAL_DRIFTS.tolist(),
            ANNUAL_VOLATILITIES.tolist(),
            CORRELATION_MATRIX.tolist()
        ]
    }

    pd.DataFrame(parameters).to_csv(
        OUTPUT_DIR / "synthetic_simulation_parameters.csv",
        index=False
    )


# --------------------------------------------------
# 8. SAVE SYNTHETIC DATASET
# --------------------------------------------------

def save_synthetic_dataset(
    prices,
    returns,
    expected_returns,
    covariance_matrix
):

    prices.to_csv(
        OUTPUT_DIR / "synthetic_stock_prices.csv"
    )

    returns.to_csv(
        OUTPUT_DIR / "synthetic_daily_returns.csv"
    )

    expected_returns.to_csv(
        OUTPUT_DIR / "synthetic_expected_returns.csv",
        header=["Expected_Return"]
    )

    covariance_matrix.to_csv(
        OUTPUT_DIR / "synthetic_covariance_matrix.csv"
    )

    save_simulation_parameters()


# --------------------------------------------------
# 9. MAIN PIPELINE
# --------------------------------------------------

def main():

    print("=" * 65)
    print("PROJECT 22 - SYNTHETIC MARKET DATA GENERATION")
    print("=" * 65)

    print("\nSimulation configuration:")
    print("Model: Correlated Geometric Brownian Motion")
    print("Assets:", NUMBER_OF_ASSETS)
    print("Price observations:", TRADING_DAYS)
    print("Daily return observations:", TRADING_DAYS - 1)
    print("Random seed:", RANDOM_SEED)

    prices = generate_synthetic_prices()

    returns = calculate_daily_returns(prices)

    expected_returns = calculate_expected_returns(
        returns
    )

    covariance_matrix = calculate_covariance_matrix(
        returns
    )

    save_synthetic_dataset(
        prices,
        returns,
        expected_returns,
        covariance_matrix
    )

    eigenvalues = np.linalg.eigvalsh(
        covariance_matrix.to_numpy()
    )

    print("\nDataset validation:")
    print("Price observations:", len(prices))
    print("Return observations:", len(returns))
    print("Number of assets:", len(prices.columns))
    print("All prices positive:", bool((prices > 0).all().all()))
    print("Returns finite:", bool(np.isfinite(returns.to_numpy()).all()))
    print("Covariance symmetric:", bool(np.allclose(
        covariance_matrix.to_numpy(),
        covariance_matrix.to_numpy().T
    )))
    print("Covariance positive semidefinite:", bool(
        eigenvalues.min() >= -1e-8
    ))
    print("Minimum covariance eigenvalue:", round(
        float(eigenvalues.min()), 8
    ))

    print("\nMinimum prices:")
    print(prices.min().round(4))

    print("\nMaximum prices:")
    print(prices.max().round(4))

    print("\nAnnualized expected returns:")
    print(expected_returns.round(4))

    print("\nAnnualized covariance matrix:")
    print(covariance_matrix.round(4))

    print("\nSaved files:")

    for file in sorted(OUTPUT_DIR.glob("*.csv")):
        print(file.name)

    print("\nSynthetic dataset generation completed.")
    print("=" * 65)


if __name__ == "__main__":
    main()
