
"""
Portfolio QUBO and Pauli Hamiltonian Model
Project 22: Quantum Multi-Objective Portfolio Optimization

Implements:
1. Binary portfolio QUBO
2. Separate risk, return, and budget-penalty Hamiltonians
3. Normalized risk and return objectives
4. Binary-to-Pauli-Z mapping: x_i = (I - Z_i) / 2
5. Combined weighted Hamiltonian
"""

from itertools import combinations

import numpy as np
import pandas as pd

from qiskit.quantum_info import SparsePauliOp
from qiskit_optimization import QuadraticProgram


NUMBER_OF_STOCKS = 6
TARGET_STOCKS = 3


# ---------------------------------------------------------
# 1. INPUT VALIDATION
# ---------------------------------------------------------

def validate_inputs(expected_returns, covariance_matrix):

    if isinstance(expected_returns, pd.Series):
        returns = expected_returns.to_numpy(dtype=float)
        stock_names = list(expected_returns.index)
    else:
        returns = np.asarray(expected_returns, dtype=float)
        stock_names = [f"Stock_{i + 1}" for i in range(len(returns))]

    if isinstance(covariance_matrix, pd.DataFrame):
        covariance = covariance_matrix.to_numpy(dtype=float)
    else:
        covariance = np.asarray(covariance_matrix, dtype=float)

    if len(returns) != NUMBER_OF_STOCKS:
        raise ValueError("Exactly 6 expected returns are required.")

    if covariance.shape != (NUMBER_OF_STOCKS, NUMBER_OF_STOCKS):
        raise ValueError("Covariance matrix must be 6 x 6.")

    if not np.isfinite(returns).all():
        raise ValueError("Expected returns contain invalid values.")

    if not np.isfinite(covariance).all():
        raise ValueError("Covariance matrix contains invalid values.")

    if not np.allclose(covariance, covariance.T):
        raise ValueError("Covariance matrix must be symmetric.")

    if len(set(stock_names)) != NUMBER_OF_STOCKS:
        raise ValueError("Stock names must be unique.")

    return returns, covariance, stock_names


# ---------------------------------------------------------
# 2. BUDGET PENALTY
# ---------------------------------------------------------

def calculate_penalty(returns, covariance):

    return max(
        1.0,
        10.0 * (
            np.max(np.abs(returns))
            + NUMBER_OF_STOCKS * np.max(np.abs(covariance))
        )
    )


# ---------------------------------------------------------
# 3. FEASIBLE PORTFOLIO ENUMERATION
# ---------------------------------------------------------

def enumerate_feasible_portfolios(target_assets=TARGET_STOCKS):

    if not 1 <= target_assets <= NUMBER_OF_STOCKS:
        raise ValueError("Invalid target asset count.")

    portfolios = []

    for selected in combinations(
        range(NUMBER_OF_STOCKS),
        target_assets
    ):
        selection = np.zeros(NUMBER_OF_STOCKS, dtype=int)
        selection[list(selected)] = 1
        portfolios.append(selection)

    return portfolios


# ---------------------------------------------------------
# 4. BINARY QUBO MODEL
# ---------------------------------------------------------

def build_portfolio_qubo(
    expected_returns,
    covariance_matrix,
    risk_weight,
    target_assets=TARGET_STOCKS,
    penalty=None
):
    """
    Minimize:

    lambda * x.T @ covariance @ x
    - (1-lambda) * expected_returns.T @ x
    + A * (sum(x)-target_assets)^2
    """

    if not 0.0 <= risk_weight <= 1.0:
        raise ValueError("Risk weight must be between 0 and 1.")

    if not 1 <= target_assets <= NUMBER_OF_STOCKS:
        raise ValueError("Invalid target asset count.")

    returns, covariance, stock_names = validate_inputs(
        expected_returns,
        covariance_matrix
    )

    if penalty is None:
        penalty = calculate_penalty(returns, covariance)

    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Penalty must be a positive finite number.")

    lam = float(risk_weight)
    n = NUMBER_OF_STOCKS

    linear = {}
    quadratic = {}

    for i in range(n):

        linear[stock_names[i]] = (
            lam * covariance[i, i]
            - (1.0 - lam) * returns[i]
            + penalty * (1 - 2 * target_assets)
        )

    for i in range(n):

        for j in range(i + 1, n):

            quadratic[(stock_names[i], stock_names[j])] = (
                2.0 * lam * covariance[i, j]
                + 2.0 * penalty
            )

    qubo = QuadraticProgram("Portfolio_Optimization")

    for name in stock_names:
        qubo.binary_var(name=name)

    qubo.minimize(
        constant=penalty * target_assets**2,
        linear=linear,
        quadratic=quadratic
    )

    return qubo


# ---------------------------------------------------------
# 5. CONVERT BINARY QUBO POLYNOMIAL TO PAULI HAMILTONIAN
# ---------------------------------------------------------

def qubo_to_sparse_pauli_op(
    constant,
    linear_coefficients,
    quadratic_coefficients,
    stock_names
):
    """
    Convert a binary polynomial into a SparsePauliOp.

    Binary mapping:

        x_i = (I - Z_i) / 2

    Therefore:

        a_i*x_i = a_i/2 * I - a_i/2 * Z_i

        b_ij*x_i*x_j =
            b_ij/4 * (I - Z_i - Z_j + Z_i*Z_j)

    Qiskit Pauli labels use the rightmost character
    for qubit 0.
    """

    n = len(stock_names)
    identity = "I" * n

    terms = [(identity, complex(constant))]

    index = {
        name: i for i, name in enumerate(stock_names)
    }

    def pauli_label(z_indices):

        label = ["I"] * n

        for qubit_index in z_indices:
            label[n - 1 - qubit_index] = "Z"

        return "".join(label)

    # Linear terms
    for name, coefficient in linear_coefficients.items():

        i = index[name]
        coefficient = float(coefficient)

        terms.append((
            identity,
            coefficient / 2.0
        ))

        terms.append((
            pauli_label([i]),
            -coefficient / 2.0
        ))

    # Quadratic terms
    for (name_i, name_j), coefficient in quadratic_coefficients.items():

        i = index[name_i]
        j = index[name_j]

        coefficient = float(coefficient)

        terms.append((
            identity,
            coefficient / 4.0
        ))

        terms.append((
            pauli_label([i]),
            -coefficient / 4.0
        ))

        terms.append((
            pauli_label([j]),
            -coefficient / 4.0
        ))

        terms.append((
            pauli_label([i, j]),
            coefficient / 4.0
        ))

    return SparsePauliOp.from_list(terms).simplify()


# ---------------------------------------------------------
# 6. BUILD SEPARATE NORMALIZED HAMILTONIANS
# ---------------------------------------------------------

def build_normalized_hamiltonians(
    expected_returns,
    covariance_matrix,
    risk_weight,
    target_assets=TARGET_STOCKS,
    penalty_strength=10.0
):
    """
    Build separate Hamiltonians:

        H_risk
        H_return
        H_penalty

    Risk and return are normalized using the maximum
    absolute objective values over feasible portfolios.

    Return is represented with a negative sign because
    the combined Hamiltonian is minimized.

    Final objective:

        H(w) = w*H_risk
             + (1-w)*H_return
             + H_penalty
    """

    if not 0.0 <= risk_weight <= 1.0:
        raise ValueError("Risk weight must be between 0 and 1.")

    if not 1 <= target_assets <= NUMBER_OF_STOCKS:
        raise ValueError("Invalid target asset count.")

    if not np.isfinite(penalty_strength) or penalty_strength <= 0:
        raise ValueError("Penalty strength must be positive.")

    returns, covariance, stock_names = validate_inputs(
        expected_returns,
        covariance_matrix
    )

    feasible = enumerate_feasible_portfolios(target_assets)

    # Calculate normalization scales from feasible portfolios.
    feasible_risks = [
        float(x @ covariance @ x)
        for x in feasible
    ]

    feasible_returns = [
        float(x @ returns)
        for x in feasible
    ]

    risk_scale = max(
        max(abs(value) for value in feasible_risks),
        1e-12
    )

    return_scale = max(
        max(abs(value) for value in feasible_returns),
        1e-12
    )

    # H_risk = x.T @ covariance @ x / risk_scale
    risk_linear = {
        stock_names[i]: covariance[i, i] / risk_scale
        for i in range(NUMBER_OF_STOCKS)
    }

    risk_quadratic = {
        (stock_names[i], stock_names[j]):
            2.0 * covariance[i, j] / risk_scale
        for i in range(NUMBER_OF_STOCKS)
        for j in range(i + 1, NUMBER_OF_STOCKS)
    }

    H_risk = qubo_to_sparse_pauli_op(
        0.0,
        risk_linear,
        risk_quadratic,
        stock_names
    )

    # H_return = -expected_return.T @ x / return_scale
    return_linear = {
        stock_names[i]: -returns[i] / return_scale
        for i in range(NUMBER_OF_STOCKS)
    }

    H_return = qubo_to_sparse_pauli_op(
        0.0,
        return_linear,
        {},
        stock_names
    )

    # H_penalty = A * (sum(x)-target_assets)^2
    penalty_linear = {
        stock_names[i]:
            penalty_strength * (1 - 2 * target_assets)
        for i in range(NUMBER_OF_STOCKS)
    }

    penalty_quadratic = {
        (stock_names[i], stock_names[j]):
            2.0 * penalty_strength
        for i in range(NUMBER_OF_STOCKS)
        for j in range(i + 1, NUMBER_OF_STOCKS)
    }

    H_penalty = qubo_to_sparse_pauli_op(
        penalty_strength * target_assets**2,
        penalty_linear,
        penalty_quadratic,
        stock_names
    )

    # Combine the three Hamiltonians.
    combined_hamiltonian = (
        float(risk_weight) * H_risk
        + (1.0 - float(risk_weight)) * H_return
        + H_penalty
    ).simplify()

    return {
        "H_risk": H_risk,
        "H_return": H_return,
        "H_penalty": H_penalty,
        "combined_hamiltonian": combined_hamiltonian,
        "risk_scale": risk_scale,
        "return_scale": return_scale,
        "penalty_strength": float(penalty_strength),
        "risk_weight": float(risk_weight),
        "stock_names": stock_names
    }


# ---------------------------------------------------------
# 7. PORTFOLIO EVALUATION
# ---------------------------------------------------------

def evaluate_portfolio(
    selection,
    expected_returns,
    covariance_matrix,
    risk_weight
):

    if not 0.0 <= risk_weight <= 1.0:
        raise ValueError("Risk weight must be between 0 and 1.")

    selection = np.asarray(selection, dtype=float)

    returns, covariance, stock_names = validate_inputs(
        expected_returns,
        covariance_matrix
    )

    if selection.shape != (NUMBER_OF_STOCKS,):
        raise ValueError("Selection must contain 6 values.")

    if not np.isin(selection, [0, 1]).all():
        raise ValueError("Selection must contain only 0 and 1.")

    portfolio_return = float(selection @ returns)

    portfolio_risk = float(
        selection @ covariance @ selection
    )

    volatility = float(
        np.sqrt(max(portfolio_risk, 0.0))
    )

    objective_value = (
        risk_weight * portfolio_risk
        - (1.0 - risk_weight) * portfolio_return
    )

    selected_stocks = [
        stock_names[i]
        for i in range(NUMBER_OF_STOCKS)
        if selection[i] == 1
    ]

    return {
        "selected_stocks": int(selection.sum()),
        "stock_names": selected_stocks,
        "expected_return": portfolio_return,
        "risk": portfolio_risk,
        "volatility": volatility,
        "objective_value": float(objective_value)
    }


# ---------------------------------------------------------
# 8. MODULE TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 55)
    print("PORTFOLIO QUBO AND HAMILTONIAN MODULE")
    print("=" * 55)

    print("Number of stocks:", NUMBER_OF_STOCKS)
    print("Target stock selection:", TARGET_STOCKS)

    portfolios = enumerate_feasible_portfolios()

    print("Feasible portfolios:", len(portfolios))
    print("Expected feasible portfolios: 20")

    if len(portfolios) != 20:
        raise RuntimeError("Feasible portfolio count is incorrect.")

    print("Binary QUBO model: Ready")
    print("Pauli-Z mapping: Ready")
    print("Normalized Hamiltonian builder: Ready")

    print("=" * 55)
