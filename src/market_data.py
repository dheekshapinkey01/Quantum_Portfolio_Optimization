
"""
Market Data Module
Project 22: Quantum Multi-Objective Portfolio Optimization

Supports:
1. REAL           - Historical Yahoo Finance data.
2. SYNTHETIC      - GBM-generated synthetic data.
3. QISKIT_FINANCE - Qiskit Finance RandomDataProvider data.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

DATA_SOURCE = "QISKIT_FINANCE"

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFOSYS": "INFY.NS",
    "HDFC_BANK": "HDFCBANK.NS",
    "ICICI_BANK": "ICICIBANK.NS",
    "ITC": "ITC.NS"
}

TRADING_DAYS = 252
NUMBER_OF_STOCKS = 6

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

SYNTHETIC_DIR = DATA_DIR / "synthetic"
QISKIT_FINANCE_DIR = DATA_DIR / "qiskit_finance"

EXPECTED_ASSETS = [
    f"SYNTH_{i}" for i in range(1, NUMBER_OF_STOCKS + 1)
]


# ============================================================
# DATA SOURCE VALIDATION
# ============================================================

def validate_data_source():

    allowed_sources = (
        "REAL",
        "SYNTHETIC",
        "QISKIT_FINANCE"
    )

    if DATA_SOURCE not in allowed_sources:
        raise ValueError(
            f"DATA_SOURCE must be one of {allowed_sources}."
        )


# ============================================================
# REAL MARKET DATA
# ============================================================

def download_real_stock_data():

    print("\nDownloading REAL historical stock data...")

    ticker_symbols = list(STOCKS.values())

    downloaded_data = yf.download(
        ticker_symbols,
        period="2y",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if downloaded_data.empty:
        raise RuntimeError("No stock data downloaded.")

    if isinstance(downloaded_data.columns, pd.MultiIndex):
        prices = downloaded_data["Close"]
    else:
        prices = downloaded_data[["Close"]]

    prices = prices.rename(
        columns={
            ticker: name
            for name, ticker in STOCKS.items()
        }
    )

    prices = prices[list(STOCKS.keys())]
    prices = prices.dropna()

    if len(prices) < TRADING_DAYS:
        raise ValueError(
            f"Insufficient historical data: {len(prices)} days."
        )

    prices = prices.tail(TRADING_DAYS)

    print("Real stock data downloaded successfully.")

    return prices


# ============================================================
# GBM SYNTHETIC MARKET DATA
# ============================================================

def load_synthetic_stock_data():

    print("\nLoading SYNTHETIC GBM market data...")

    price_file = (
        SYNTHETIC_DIR / "synthetic_stock_prices.csv"
    )

    if not price_file.exists():
        raise FileNotFoundError(price_file)

    prices = pd.read_csv(
        price_file,
        index_col=0,
        parse_dates=True
    )

    if list(prices.columns) != EXPECTED_ASSETS:
        raise ValueError(
            "GBM asset names or ordering do not match."
        )

    print("GBM synthetic data loaded successfully.")

    return prices


# ============================================================
# QISKIT FINANCE MARKET DATA
# ============================================================

def load_qiskit_finance_stock_data():

    print("\nLoading QISKIT FINANCE market data...")

    price_file = (
        QISKIT_FINANCE_DIR
        / "qiskit_finance_stock_prices.csv"
    )

    if not price_file.exists():
        raise FileNotFoundError(
            f"Qiskit Finance price file not found: {price_file}"
        )

    prices = pd.read_csv(
        price_file,
        index_col=0,
        parse_dates=True
    )

    if list(prices.columns) != EXPECTED_ASSETS:
        raise ValueError(
            "Qiskit Finance asset names or ordering do not match."
        )

    print("Qiskit Finance data loaded successfully.")

    return prices


# ============================================================
# COMMON DATA LOADER
# ============================================================

def download_stock_data():

    validate_data_source()

    print("\nSelected data source:", DATA_SOURCE)

    if DATA_SOURCE == "REAL":

        prices = download_real_stock_data()

    elif DATA_SOURCE == "SYNTHETIC":

        prices = load_synthetic_stock_data()

    else:

        prices = load_qiskit_finance_stock_data()

    if prices.shape != (
        TRADING_DAYS,
        NUMBER_OF_STOCKS
    ):
        raise ValueError(
            f"Expected {(TRADING_DAYS, NUMBER_OF_STOCKS)}, "
            f"received {prices.shape}."
        )

    if not np.isfinite(prices.to_numpy(dtype=float)).all():
        raise ValueError("Price data contains invalid values.")

    if (prices <= 0).any().any():
        raise ValueError("All prices must be positive.")

    print("Number of assets:", prices.shape[1])
    print("Price observations:", len(prices))

    return prices


# ============================================================
# FINANCIAL CALCULATIONS
# ============================================================

def calculate_daily_returns(prices):

    returns = prices.pct_change().dropna()

    print("\nDaily returns calculated.")
    print("Daily return observations:", len(returns))

    return returns


def calculate_expected_returns(returns):

    return returns.mean() * TRADING_DAYS


def calculate_covariance_matrix(returns):

    return returns.cov() * TRADING_DAYS


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_market_data(
    prices,
    returns,
    expected_returns,
    covariance_matrix
):

    if prices.shape != (TRADING_DAYS, NUMBER_OF_STOCKS):
        raise ValueError("Invalid price dimensions.")

    if returns.shape != (
        TRADING_DAYS - 1,
        NUMBER_OF_STOCKS
    ):
        raise ValueError("Invalid daily return dimensions.")

    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("Invalid price values.")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Invalid daily return values.")

    if not np.isfinite(expected_returns.to_numpy()).all():
        raise ValueError("Invalid expected return values.")

    covariance_values = covariance_matrix.to_numpy()

    if not np.isfinite(covariance_values).all():
        raise ValueError("Invalid covariance values.")

    if not np.allclose(
        covariance_values,
        covariance_values.T,
        atol=1e-10
    ):
        raise ValueError("Covariance matrix is not symmetric.")

    eigenvalues = np.linalg.eigvalsh(covariance_values)

    if eigenvalues.min() < -1e-8:
        raise ValueError(
            "Covariance matrix is not positive semidefinite."
        )

    if list(prices.columns) != list(returns.columns):
        raise ValueError("Price and return asset order mismatch.")

    if list(expected_returns.index) != list(prices.columns):
        raise ValueError("Expected return asset order mismatch.")

    if list(covariance_matrix.index) != list(prices.columns):
        raise ValueError("Covariance row order mismatch.")

    if list(covariance_matrix.columns) != list(prices.columns):
        raise ValueError("Covariance column order mismatch.")

    print("\nMarket data validation successful.")
    print("Covariance positive semidefinite: True")
    print("Minimum covariance eigenvalue:", eigenvalues.min())


# ============================================================
# SAVE DATASETS
# ============================================================

def save_datasets(
    prices,
    returns,
    expected_returns,
    covariance_matrix
):

    if DATA_SOURCE != "REAL":

        print("\nOriginal source datasets remain unchanged.")
        print("No existing market-data CSV files overwritten.")

        return

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    prices.to_csv(DATA_DIR / "stock_prices.csv")
    returns.to_csv(DATA_DIR / "daily_returns.csv")

    expected_returns.to_frame(
        name="Expected_Return"
    ).to_csv(DATA_DIR / "expected_returns.csv")

    covariance_matrix.to_csv(
        DATA_DIR / "covariance_matrix.csv"
    )

    print("\nReal-market datasets saved successfully.")


# ============================================================
# MAIN DATA PIPELINE
# ============================================================

def main():

    prices = download_stock_data()

    returns = calculate_daily_returns(prices)

    expected_returns = calculate_expected_returns(returns)

    covariance_matrix = calculate_covariance_matrix(returns)

    validate_market_data(
        prices,
        returns,
        expected_returns,
        covariance_matrix
    )

    print("\nANNUALIZED EXPECTED RETURNS")
    print((expected_returns * 100).round(2).astype(str) + "%")

    print("\nANNUALIZED COVARIANCE MATRIX")
    print(covariance_matrix.round(6))

    save_datasets(
        prices,
        returns,
        expected_returns,
        covariance_matrix
    )

    print("\nMarket data pipeline completed successfully.")
    print("Data source:", DATA_SOURCE)


if __name__ == "__main__":
    main()
