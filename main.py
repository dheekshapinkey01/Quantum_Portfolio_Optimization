
"""
Main Experiment Pipeline
Project 22: Quantum Multi-Objective Portfolio Optimization

Workflow:
1. Load and validate market data.
2. Generate all valid 3-stock portfolios.
3. Run classical exact enumeration.
4. Run statevector QAOA.
5. Run noisy QAOA.
6. Compare classical and quantum results.
7. Analyze classical and quantum Pareto frontiers.
8. Calculate hypervolume using one common reference point.
9. Generate project graphs.
10. Save experiment results.
"""

from pathlib import Path
from itertools import combinations
from math import comb
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.market_data import (
    DATA_SOURCE,
    download_stock_data,
    calculate_daily_returns,
    calculate_expected_returns,
    calculate_covariance_matrix,
    validate_market_data,
    save_datasets
)

from src.portfolio_qubo import evaluate_portfolio

from src.mo_qaoa_solver import (
    run_risk_weight_sweep,
    RISK_WEIGHTS,
    SHOTS,
    QAOA_REPS
)

from src.pareto_analyzer import (
    calculate_reference_point,
    calculate_hypervolume
)

from src.portfolio_visualizations import (
    generate_portfolio_visualizations
)


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = PROJECT_ROOT / "outputs" / DATA_SOURCE.lower()

GRAPH_DIR = OUTPUT_DIR / "graphs"
RESULT_DIR = OUTPUT_DIR / "results"

NUMBER_OF_STOCKS = 6
TARGET_STOCKS = 3
RISK_FREE_RATE = 0.02


# --------------------------------------------------
# COMMON UTILITIES
# --------------------------------------------------

def ensure_output_directories():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)


def selection_to_string(selection):

    values = np.asarray(selection, dtype=int).flatten()

    if len(values) != NUMBER_OF_STOCKS:
        raise ValueError(
            f"Expected {NUMBER_OF_STOCKS} decision variables."
        )

    if not np.isin(values, [0, 1]).all():
        raise ValueError(
            "Selection vector must contain only binary values."
        )

    return "".join(map(str, values.tolist()))


def serialize_value(value):

    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist())

    if isinstance(value, (np.integer, np.floating)):
        return value.item()

    if isinstance(value, dict):
        return json.dumps(value, default=str)

    if isinstance(value, (list, tuple)):
        return json.dumps(value, default=str)

    return value


def calculate_pareto_frontier(results):

    """
    Identify non-dominated portfolios.

    Objectives:
    - Minimize volatility.
    - Maximize expected return.
    """

    if results.empty:
        return pd.DataFrame()

    required_columns = {
        "expected_return",
        "volatility"
    }

    if not required_columns.issubset(results.columns):
        raise ValueError(
            "Pareto input is missing required columns."
        )

    data = results.copy()

    data["expected_return"] = pd.to_numeric(
        data["expected_return"],
        errors="coerce"
    )

    data["volatility"] = pd.to_numeric(
        data["volatility"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["expected_return", "volatility"]
    ).reset_index(drop=True)

    frontier_indices = []

    for i, candidate in data.iterrows():

        dominated = False

        for j, other in data.iterrows():

            if i == j:
                continue

            no_worse = (
                other["volatility"] <= candidate["volatility"]
                and
                other["expected_return"] >= candidate["expected_return"]
            )

            strictly_better = (
                other["volatility"] < candidate["volatility"]
                or
                other["expected_return"] > candidate["expected_return"]
            )

            if no_worse and strictly_better:
                dominated = True
                break

        if not dominated:
            frontier_indices.append(i)

    frontier = data.loc[frontier_indices].copy()

    frontier = frontier.drop_duplicates(
        subset=["volatility", "expected_return"]
    )

    return frontier.sort_values(
        "volatility"
    ).reset_index(drop=True)


# --------------------------------------------------
# 1. MARKET DATA PIPELINE
# --------------------------------------------------

def prepare_market_data():

    print("\n" + "=" * 60)
    print("STEP 1: MARKET DATA PREPARATION")
    print("=" * 60)

    print("Selected data source:", DATA_SOURCE)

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

    save_datasets(
        prices,
        returns,
        expected_returns,
        covariance_matrix
    )

    print("\nAnnualized Expected Returns:")
    print(
        (expected_returns * 100).round(2).astype(str) + "%"
    )

    print("\nAnnualized Covariance Matrix:")
    print(covariance_matrix.round(6))

    return expected_returns, covariance_matrix


# --------------------------------------------------
# 2. CLASSICAL EXACT ENUMERATION
# --------------------------------------------------

def run_classical_optimization(
    expected_returns,
    covariance_matrix
):

    print("\n" + "=" * 60)
    print("STEP 2: CLASSICAL EXACT ENUMERATION")
    print("=" * 60)

    stock_names = list(expected_returns.index)

    if len(stock_names) != NUMBER_OF_STOCKS:
        raise ValueError(
            f"Expected {NUMBER_OF_STOCKS} assets, "
            f"received {len(stock_names)}."
        )

    all_portfolios = []
    optimal_results = []

    portfolio_combinations = list(
        combinations(
            range(NUMBER_OF_STOCKS),
            TARGET_STOCKS
        )
    )

    print(
        "Total possible binary combinations:",
        2 ** NUMBER_OF_STOCKS
    )

    print(
        "Number of feasible portfolios:",
        len(portfolio_combinations)
    )

    # Enumerate all unique feasible portfolios.
    for combination in portfolio_combinations:

        selection = np.zeros(
            NUMBER_OF_STOCKS,
            dtype=int
        )

        selection[list(combination)] = 1

        metrics = evaluate_portfolio(
            selection,
            expected_returns,
            covariance_matrix,
            0.5
        )

        selected_stocks = [
            stock_names[i]
            for i in combination
        ]

        all_portfolios.append({
            "method": "Classical Exact",
            "selected_stocks": ", ".join(selected_stocks),
            "selection_vector": selection_to_string(selection),
            "number_selected": int(selection.sum()),
            "expected_return": metrics["expected_return"],
            "risk": metrics["risk"],
            "volatility": metrics["volatility"],
            "sharpe_ratio": (
                (metrics["expected_return"] - RISK_FREE_RATE)
                / metrics["volatility"]
                if metrics["volatility"] > 0
                else np.nan
            ),
            "is_feasible": True
        })

    classical_all = pd.DataFrame(all_portfolios)

    # Find the optimal classical portfolio at every risk weight.
    for risk_weight in RISK_WEIGHTS:

        candidates = []

        for combination in portfolio_combinations:

            selection = np.zeros(
                NUMBER_OF_STOCKS,
                dtype=int
            )

            selection[list(combination)] = 1

            metrics = evaluate_portfolio(
                selection,
                expected_returns,
                covariance_matrix,
                float(risk_weight)
            )

            selected_stocks = [
                stock_names[i]
                for i in combination
            ]

            candidates.append({
                "method": "Classical Exact",
                "simulation_type": "classical",
                "risk_weight": float(risk_weight),
                "selected_stocks": ", ".join(selected_stocks),
                "selection_vector": selection_to_string(selection),
                "number_selected": int(selection.sum()),
                "expected_return": metrics["expected_return"],
                "risk": metrics["risk"],
                "volatility": metrics["volatility"],
                "objective_value": metrics["objective_value"],
                "is_feasible": True
            })

        best = min(
            candidates,
            key=lambda item: item["objective_value"]
        )

        optimal_results.append(best)

        print(f"\nRisk weight: {risk_weight:.1f}")
        print("Best portfolio:", best["selected_stocks"])
        print(
            "Expected return:",
            round(best["expected_return"], 6)
        )
        print(
            "Volatility:",
            round(best["volatility"], 6)
        )
        print(
            "Objective:",
            round(best["objective_value"], 6)
        )

    classical_optimal = pd.DataFrame(optimal_results)

    print("\nClassical enumeration completed.")
    print("Unique feasible portfolios:", len(classical_all))
    print("Risk-weight experiments:", len(classical_optimal))

    return classical_all, classical_optimal


# --------------------------------------------------
# 3. QUANTUM RESULT ENRICHMENT
# --------------------------------------------------

def enrich_quantum_results(
    qaoa_results,
    expected_returns,
    covariance_matrix,
    simulation_type
):

    stock_names = list(expected_returns.index)

    enriched_results = []

    for result in qaoa_results:

        selection = np.asarray(
            result["selection_vector"],
            dtype=int
        ).flatten()

        if len(selection) != NUMBER_OF_STOCKS:
            raise ValueError(
                "QAOA returned an invalid selection vector."
            )

        if not np.isin(selection, [0, 1]).all():
            raise ValueError(
                "QAOA selection vector must contain only binary values."
            )

        number_selected = int(selection.sum())

        is_feasible = (
            number_selected == TARGET_STOCKS
            and bool(result["is_feasible"])
        )

        selected_stocks = [
            stock_names[i]
            for i in range(NUMBER_OF_STOCKS)
            if selection[i] == 1
        ]

        row = {
            key: serialize_value(value)
            for key, value in result.items()
        }

        if number_selected > 0:

            metrics = evaluate_portfolio(
                selection,
                expected_returns,
                covariance_matrix,
                float(result["risk_weight"])
            )

            expected_return = metrics["expected_return"]
            risk = metrics["risk"]
            volatility = metrics["volatility"]
            objective_value = metrics["objective_value"]

            sharpe_ratio = (
                (expected_return - RISK_FREE_RATE) / volatility
                if volatility > 0
                else np.nan
            )

        else:

            expected_return = np.nan
            risk = np.nan
            volatility = np.nan
            objective_value = np.nan
            sharpe_ratio = np.nan

        row.update({
            "method": "QAOA",
            "simulation_type": simulation_type,
            "risk_weight": float(result["risk_weight"]),
            "selected_stocks": ", ".join(selected_stocks),
            "selection_vector": selection_to_string(selection),
            "number_selected": number_selected,
            "expected_return": expected_return,
            "risk": risk,
            "volatility": volatility,
            "sharpe_ratio": sharpe_ratio,
            "objective_value": objective_value,
            "qaoa_original_objective": result.get("objective_value"),
            "hamiltonian_energy": result.get("hamiltonian_energy"),
            "is_feasible": is_feasible,
            "shots": result.get("shots", SHOTS),
            "feasible_shots": result.get("feasible_shots"),
            "infeasible_shots": result.get("infeasible_shots"),
            "feasibility_rate": result.get("feasibility_rate"),
            "top_feasible_bitstring": result.get(
                "top_feasible_bitstring"
            ),
            "top_feasible_probability": result.get(
                "top_feasible_probability"
            ),
            "measurement_counts": serialize_value(
                result.get("measurement_counts", {})
            ),
            "feasible_portfolios": serialize_value(
                result.get("feasible_portfolios", [])
            ),
            "optimizer_success": result.get("optimizer_success"),
            "optimizer_message": result.get("optimizer_message"),
            "optimizer_evaluations": result.get(
                "optimizer_evaluations"
            ),
            "optimal_parameters": serialize_value(
                result.get("optimal_parameters", [])
            ),
            "qaoa_depth": result.get("qaoa_depth", QAOA_REPS)
        })

        enriched_results.append(row)

    return pd.DataFrame(enriched_results)


# --------------------------------------------------
# 4. RUN QUANTUM EXPERIMENTS
# --------------------------------------------------

def run_quantum_experiments(
    expected_returns,
    covariance_matrix
):

    print("\n" + "=" * 60)
    print("STEP 3: STATEVECTOR QAOA EXPERIMENT")
    print("=" * 60)

    statevector_raw = run_risk_weight_sweep(
        expected_returns,
        covariance_matrix,
        simulation_type="statevector"
    )

    statevector_results = enrich_quantum_results(
        statevector_raw,
        expected_returns,
        covariance_matrix,
        "statevector"
    )

    print("\n" + "=" * 60)
    print("STEP 4: NOISY QAOA EXPERIMENT")
    print("=" * 60)

    noisy_raw = run_risk_weight_sweep(
        expected_returns,
        covariance_matrix,
        simulation_type="noisy"
    )

    noisy_results = enrich_quantum_results(
        noisy_raw,
        expected_returns,
        covariance_matrix,
        "noisy"
    )

    noisy_half = noisy_results[
        np.isclose(
            pd.to_numeric(
                noisy_results["risk_weight"],
                errors="coerce"
            ),
            0.5
        )
    ]

    if noisy_half.empty:
        raise RuntimeError(
            "Noisy QAOA experiment at risk weight 0.5 is missing."
        )

    print("\nNoisy QAOA risk-weight 0.5 experiment verified.")

    return statevector_results, noisy_results


# --------------------------------------------------
# 5. SAVE EXPERIMENT RESULTS
# --------------------------------------------------

def save_experiment_results(
    classical_all,
    classical_optimal,
    statevector_results,
    noisy_results
):

    ensure_output_directories()

    classical_all.to_csv(
        RESULT_DIR / "classical_all_portfolios.csv",
        index=False
    )

    classical_optimal.to_csv(
        RESULT_DIR / "classical_optimal_results.csv",
        index=False
    )

    statevector_results.to_csv(
        RESULT_DIR / "statevector_qaoa_results.csv",
        index=False
    )

    noisy_results.to_csv(
        RESULT_DIR / "noisy_qaoa_results.csv",
        index=False
    )

    quantum_results = pd.concat(
        [statevector_results, noisy_results],
        ignore_index=True
    )

    quantum_results.to_csv(
        RESULT_DIR / "quantum_comparison_results.csv",
        index=False
    )

    print("\nExperiment CSV files saved successfully.")


# --------------------------------------------------
# 6. CLASSICAL VS QUANTUM COMPARISON
# --------------------------------------------------

def compare_results(
    classical_optimal,
    statevector_results,
    noisy_results
):

    print("\n" + "=" * 60)
    print("STEP 5: CLASSICAL VS QUANTUM COMPARISON")
    print("=" * 60)

    comparison = pd.concat(
        [
            classical_optimal,
            statevector_results,
            noisy_results
        ],
        ignore_index=True,
        sort=False
    )

    comparison_path = RESULT_DIR / "method_comparison.csv"

    comparison.to_csv(
        comparison_path,
        index=False
    )

    summary = comparison.groupby(
        ["method", "simulation_type"],
        dropna=False
    ).agg(
        average_return=("expected_return", "mean"),
        average_volatility=("volatility", "mean"),
        feasible_solutions=("is_feasible", "sum")
    )

    print("\nComparison summary:")
    print(summary.round(6))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        classical_optimal["risk_weight"],
        classical_optimal["objective_value"],
        marker="o",
        linewidth=2,
        label="Classical Exact"
    )

    ax.plot(
        statevector_results["risk_weight"],
        statevector_results["objective_value"],
        marker="s",
        linewidth=2,
        label="Statevector QAOA"
    )

    ax.plot(
        noisy_results["risk_weight"],
        noisy_results["objective_value"],
        marker="^",
        linewidth=2,
        label="Noisy QAOA"
    )

    ax.set_xlabel("Risk Weight")
    ax.set_ylabel("Financial Portfolio Objective")

    ax.set_title(
        "Classical and Quantum Portfolio Optimization",
        fontweight="bold"
    )

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    graph_path = GRAPH_DIR / "classical_quantum_comparison.png"

    fig.savefig(
        graph_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nComparison CSV saved:", comparison_path)
    print("Comparison graph saved:", graph_path)

    return comparison


# --------------------------------------------------
# 7. PARETO FRONTIER AND HYPERVOLUME ANALYSIS
# --------------------------------------------------

def run_pareto_analysis(
    classical_all,
    statevector_results,
    noisy_results
):

    print("\n" + "=" * 60)
    print("STEP 6: PARETO FRONTIER AND HYPERVOLUME ANALYSIS")
    print("=" * 60)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Validate exact classical portfolio universe.
    # --------------------------------------------------

    required_columns = {
        "selection_vector",
        "number_selected",
        "expected_return",
        "risk",
        "volatility",
        "sharpe_ratio",
        "is_feasible"
    }

    if not required_columns.issubset(classical_all.columns):
        raise ValueError(
            "Classical portfolio data is missing required columns."
        )

    classical = classical_all.copy()

    classical["selection_vector"] = (
        classical["selection_vector"].astype(str).str.strip()
    )

    classical = classical[
        classical["is_feasible"].astype(bool)
        & (classical["number_selected"] == TARGET_STOCKS)
    ].copy()

    expected_count = comb(NUMBER_OF_STOCKS, TARGET_STOCKS)

    if len(classical) != expected_count:
        raise ValueError(
            f"Expected {expected_count} feasible classical portfolios, "
            f"found {len(classical)}."
        )

    if classical["selection_vector"].duplicated().any():
        raise ValueError(
            "Duplicate classical selection vectors detected."
        )

    for vector in classical["selection_vector"]:

        if (
            len(vector) != NUMBER_OF_STOCKS
            or any(bit not in "01" for bit in vector)
            or vector.count("1") != TARGET_STOCKS
        ):
            raise ValueError(
                f"Invalid classical selection vector: {vector}"
            )

    classical_lookup = classical.set_index("selection_vector")

    # --------------------------------------------------
    # Calculate classical frontier and common reference.
    # --------------------------------------------------

    classical_frontier = calculate_pareto_frontier(classical)

    reference_point = calculate_reference_point(classical)

    print("\nCommon hypervolume reference point:")
    print(reference_point)

    with open(
        RESULT_DIR / "hypervolume_reference_point.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(reference_point, file, indent=4)

    # --------------------------------------------------
    # Validate quantum candidates against exact portfolios.
    # --------------------------------------------------

    def validate_quantum_candidates(results, simulation_type):

        required = {
            "simulation_type",
            "selection_vector",
            "number_selected",
            "expected_return",
            "volatility",
            "is_feasible"
        }

        if not required.issubset(results.columns):
            raise ValueError(
                f"{simulation_type} results are missing required columns."
            )

        candidates = results[
            (results["simulation_type"] == simulation_type)
            & (results["is_feasible"].astype(bool))
        ].copy()

        validated_rows = []

        for _, row in candidates.iterrows():

            vector = str(row["selection_vector"]).strip()

            if (
                len(vector) != NUMBER_OF_STOCKS
                or any(bit not in "01" for bit in vector)
                or vector.count("1") != TARGET_STOCKS
            ):
                raise ValueError(
                    f"Invalid quantum selection vector: {vector}"
                )

            if vector not in classical_lookup.index:
                raise ValueError(
                    f"Quantum selection {vector} is absent "
                    "from the exact classical universe."
                )

            exact = classical_lookup.loc[vector]

            quantum_return = float(row["expected_return"])
            quantum_volatility = float(row["volatility"])

            if not np.isclose(
                quantum_return,
                float(exact["expected_return"]),
                rtol=1e-7,
                atol=1e-9
            ):
                raise ValueError(
                    f"Expected return mismatch for {vector}: "
                    f"quantum={quantum_return}, "
                    f"classical={exact['expected_return']}"
                )

            if not np.isclose(
                quantum_volatility,
                float(exact["volatility"]),
                rtol=1e-7,
                atol=1e-9
            ):
                raise ValueError(
                    f"Volatility mismatch for {vector}: "
                    f"quantum={quantum_volatility}, "
                    f"classical={exact['volatility']}"
                )

            corrected = row.to_dict()

            corrected.update({
                "selection_vector": vector,
                "number_selected": TARGET_STOCKS,
                "selected_stocks": exact["selected_stocks"],
                "expected_return": float(exact["expected_return"]),
                "risk": float(exact["risk"]),
                "volatility": float(exact["volatility"]),
                "sharpe_ratio": float(exact["sharpe_ratio"]),
                "is_feasible": True
            })

            validated_rows.append(corrected)

        validated = pd.DataFrame(validated_rows)

        if not validated.empty:

            validated = validated.drop_duplicates(
                subset=["selection_vector"]
            ).reset_index(drop=True)

        print(
            f"\n{simulation_type.title()} validated portfolios:",
            len(validated)
        )

        return validated

    statevector_candidates = validate_quantum_candidates(
        statevector_results,
        "statevector"
    )

    noisy_candidates = validate_quantum_candidates(
        noisy_results,
        "noisy"
    )

    if statevector_candidates.empty:
        raise ValueError("No feasible statevector candidates found.")

    if noisy_candidates.empty:
        raise ValueError("No feasible noisy candidates found.")

    # --------------------------------------------------
    # Calculate separate Pareto frontiers.
    # --------------------------------------------------

    statevector_frontier = calculate_pareto_frontier(
        statevector_candidates
    )

    noisy_frontier = calculate_pareto_frontier(
        noisy_candidates
    )

    combined_candidates = pd.concat(
        [
            statevector_candidates,
            noisy_candidates
        ],
        ignore_index=True
    ).drop_duplicates(
        subset=["selection_vector"]
    )

    quantum_frontier = calculate_pareto_frontier(
        combined_candidates
    )

    # --------------------------------------------------
    # Save candidates and frontiers.
    # --------------------------------------------------

    output_data = {
        "classical_pareto_frontier.csv": classical_frontier,
        "statevector_pareto_candidates.csv": statevector_candidates,
        "noisy_pareto_candidates.csv": noisy_candidates,
        "quantum_pareto_candidates.csv": combined_candidates,
        "statevector_pareto_frontier.csv": statevector_frontier,
        "noisy_pareto_frontier.csv": noisy_frontier,
        "quantum_pareto_frontier.csv": quantum_frontier
    }

    for filename, dataframe in output_data.items():

        dataframe.to_csv(
            RESULT_DIR / filename,
            index=False
        )

    # --------------------------------------------------
    # Calculate hypervolume using the same reference.
    # --------------------------------------------------

    classical_hv = calculate_hypervolume(
        classical_frontier,
        reference_point=reference_point
    )

    statevector_hv = calculate_hypervolume(
        statevector_frontier,
        reference_point=reference_point
    )

    noisy_hv = calculate_hypervolume(
        noisy_frontier,
        reference_point=reference_point
    )

    baseline = classical_hv["hypervolume"]

    hypervolume_results = pd.DataFrame([
        {
            "method": "Classical Exact",
            "hypervolume": baseline
        },
        {
            "method": "Statevector QAOA",
            "hypervolume": statevector_hv["hypervolume"]
        },
        {
            "method": "Noisy QAOA",
            "hypervolume": noisy_hv["hypervolume"]
        }
    ])

    hypervolume_results["recovery_percentage"] = (
        hypervolume_results["hypervolume"] / baseline * 100
        if baseline > 0
        else np.nan
    )

    # Exact classical enumeration must dominate its subsets.
    tolerance = 1e-9

    if statevector_hv["hypervolume"] > baseline + tolerance:
        raise RuntimeError(
            "Statevector hypervolume exceeds exact classical baseline."
        )

    if noisy_hv["hypervolume"] > baseline + tolerance:
        raise RuntimeError(
            "Noisy hypervolume exceeds exact classical baseline."
        )

    hypervolume_results.to_csv(
        RESULT_DIR / "hypervolume_comparison.csv",
        index=False
    )

    # --------------------------------------------------
    # Print results.
    # --------------------------------------------------

    print("\nPARETO FRONTIER COUNTS")

    print("Classical:", len(classical_frontier))
    print("Statevector:", len(statevector_frontier))
    print("Noisy:", len(noisy_frontier))
    print("Combined QAOA:", len(quantum_frontier))

    print("\nHYPERVOLUME COMPARISON")

    print(
        hypervolume_results.round(6).to_string(index=False)
    )

    print("\nQuantum portfolio validation successful.")
    print("Hypervolume results saved successfully.")

    return classical_frontier, quantum_frontier


# --------------------------------------------------
# 8. GENERATE PROJECT GRAPHS
# --------------------------------------------------

def generate_project_graphs():

    print("\n" + "=" * 60)
    print("STEP 7: PORTFOLIO ANALYSIS GRAPHS")
    print("=" * 60)

    generate_portfolio_visualizations()


# --------------------------------------------------
# 9. MAIN EXECUTION
# --------------------------------------------------

def main():

    ensure_output_directories()

    print("\n")
    print("=" * 60)
    print("PROJECT 22")
    print("QUANTUM MULTI-OBJECTIVE PORTFOLIO OPTIMIZATION")
    print("=" * 60)

    print("\nConfiguration:")
    print("Data source:", DATA_SOURCE)
    print("Number of stocks:", NUMBER_OF_STOCKS)
    print("Stocks selected:", TARGET_STOCKS)
    print("QAOA depth:", QAOA_REPS)
    print("Measurement shots:", SHOTS)
    print("Risk weights:", RISK_WEIGHTS.tolist())

    # Step 1: Market data.
    expected_returns, covariance_matrix = prepare_market_data()

    # Step 2: Classical exact optimization.
    classical_all, classical_optimal = run_classical_optimization(
        expected_returns,
        covariance_matrix
    )

    # Steps 3 and 4: Quantum experiments.
    statevector_results, noisy_results = run_quantum_experiments(
        expected_returns,
        covariance_matrix
    )

    # Step 5: Save experiment results.
    save_experiment_results(
        classical_all,
        classical_optimal,
        statevector_results,
        noisy_results
    )

    # Step 6: Classical and quantum comparison.
    compare_results(
        classical_optimal,
        statevector_results,
        noisy_results
    )

    # Step 7: Pareto and hypervolume analysis.
    classical_frontier, quantum_frontier = run_pareto_analysis(
        classical_all,
        statevector_results,
        noisy_results
    )

    # Step 8: Generate project graphs.
    generate_project_graphs()

    # Final summary.
    print("\n" + "=" * 60)
    print("PROJECT 22 EXPERIMENT PIPELINE COMPLETED")
    print("=" * 60)

    print("\nTotal binary combinations:", 2 ** NUMBER_OF_STOCKS)
    print("Total feasible classical portfolios:", len(classical_all))
    print("Classical optimal solutions:", len(classical_optimal))
    print("Statevector QAOA experiments:", len(statevector_results))
    print("Noisy QAOA experiments:", len(noisy_results))
    print("Classical Pareto frontier:", len(classical_frontier))
    print("Combined QAOA Pareto frontier:", len(quantum_frontier))

    print("\nGraphs directory:")
    print(GRAPH_DIR)

    print("\nResults directory:")
    print(RESULT_DIR)


if __name__ == "__main__":
    main()
