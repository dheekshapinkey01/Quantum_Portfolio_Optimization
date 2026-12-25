
"""
Multi-Objective QAOA Solver
Project 22: Quantum Multi-Objective Portfolio Optimization

Implements:
1. QAOAAnsatz with p=2
2. Four variational parameters
3. COBYLA optimization
4. Warm-starting across risk weights
5. StatevectorSampler experiment
6. Noisy AerSimulator experiment
7. 4096-shot measurement distributions
8. Shot-level constraint feasibility
9. Feasible-solution post-selection
10. Convergence history tracking
11. Data-source-specific output directories
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import minimize

from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler

from qiskit.transpiler.preset_passmanagers import (
    generate_preset_pass_manager
)

from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler

from qiskit_aer.noise import (
    NoiseModel,
    depolarizing_error,
    ReadoutError
)

from src.market_data import DATA_SOURCE

from src.portfolio_qubo import (
    NUMBER_OF_STOCKS,
    TARGET_STOCKS,
    build_normalized_hamiltonians,
    evaluate_portfolio
)


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

QAOA_REPS = 2
SHOTS = 4096
MAX_ITERATIONS = 100

RISK_WEIGHTS = np.round(
    np.arange(0.0, 1.01, 0.1),
    1
)

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = (
    PROJECT_ROOT /
    "outputs" /
    DATA_SOURCE.lower()
)

RESULTS_DIR = OUTPUT_DIR / "results"
GRAPHS_DIR = OUTPUT_DIR / "graphs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

CONVERGENCE_RECORDS = []


# --------------------------------------------------
# 1. STATEVECTOR SAMPLER
# --------------------------------------------------

def create_statevector_sampler():

    return StatevectorSampler(
        default_shots=SHOTS,
        seed=RANDOM_SEED
    )


# --------------------------------------------------
# 2. NOISY SAMPLER
# --------------------------------------------------

def create_noisy_sampler():
    """
    Noise configuration:

    CX depolarizing error = 1.5%
    Readout error = 3%
    Measurement shots = 4096
    """

    noise_model = NoiseModel()

    cx_error = depolarizing_error(
        0.015,
        2
    )

    noise_model.add_all_qubit_quantum_error(
        cx_error,
        ["cx"]
    )

    readout_error = ReadoutError([
        [0.97, 0.03],
        [0.03, 0.97]
    ])

    noise_model.add_all_qubit_readout_error(
        readout_error
    )

    backend = AerSimulator(
        noise_model=noise_model
    )

    pass_manager = generate_preset_pass_manager(
        optimization_level=1,
        backend=backend
    )

    sampler = AerSampler(
        options={
            "backend_options": {
                "noise_model": noise_model
            },
            "run_options": {
                "shots": SHOTS,
                "seed": RANDOM_SEED
            }
        }
    )

    return sampler, pass_manager


# --------------------------------------------------
# 3. PREPARE MEASUREMENT CIRCUIT
# --------------------------------------------------

def prepare_qaoa_circuit(
    hamiltonian,
    pass_manager=None
):
    """
    Construct QAOAAnsatz with p=2.

    Six stock variables are represented by six qubits.
    The circuit has four variational parameters.
    """

    ansatz = QAOAAnsatz(
        cost_operator=hamiltonian,
        reps=QAOA_REPS
    )

    if ansatz.num_qubits != NUMBER_OF_STOCKS:
        raise ValueError(
            "QAOA circuit must contain exactly 6 qubits."
        )

    parameter_order = list(ansatz.parameters)

    if len(parameter_order) != 4:
        raise ValueError(
            f"Expected 4 QAOA parameters, "
            f"but received {len(parameter_order)}."
        )

    measured_circuit = ansatz.copy()
    measured_circuit.measure_all()

    if pass_manager is not None:
        measured_circuit = pass_manager.run(
            measured_circuit
        )

    return measured_circuit, parameter_order


# --------------------------------------------------
# 4. MEASUREMENT COUNTS
# --------------------------------------------------

def get_measurement_counts(
    sampler,
    circuit
):

    job = sampler.run(
        [circuit],
        shots=SHOTS
    )

    result = job.result()

    counts = result[0].data.meas.get_counts()

    return {
        str(bitstring).replace(" ", ""): int(count)
        for bitstring, count in counts.items()
    }


# --------------------------------------------------
# 5. CALCULATE ENERGY FROM MEASUREMENTS
# --------------------------------------------------

def calculate_sampled_energy(
    counts,
    energy_values
):

    total_shots = sum(counts.values())

    if total_shots == 0:
        raise ValueError(
            "No measurement shots received."
        )

    energy_sum = 0.0

    for bitstring, count in counts.items():

        state_index = int(bitstring, 2)

        energy = float(
            np.real(energy_values[state_index])
        )

        energy_sum += energy * count

    return float(
        energy_sum / total_shots
    )


# --------------------------------------------------
# 6. DECODE MEASURED BITSTRING
# --------------------------------------------------

def decode_bitstring(bitstring):

    cleaned = str(bitstring).replace(" ", "")

    if len(cleaned) != NUMBER_OF_STOCKS:
        raise ValueError(
            "Measurement bitstring must contain 6 bits."
        )

    return np.array(
        [int(bit) for bit in cleaned[::-1]],
        dtype=int
    )


# --------------------------------------------------
# 7. ANALYZE MEASUREMENT DISTRIBUTION
# --------------------------------------------------

def analyze_measurements(
    counts,
    energy_values,
    expected_returns,
    covariance_matrix,
    risk_weight
):

    total_shots = sum(counts.values())

    feasible_shots = 0
    feasible_counts = {}

    for bitstring, count in counts.items():

        selection = decode_bitstring(bitstring)

        if int(selection.sum()) == TARGET_STOCKS:

            feasible_shots += count

            feasible_counts[bitstring] = count

    feasibility_rate = (
        100.0 * feasible_shots / total_shots
        if total_shots > 0
        else 0.0
    )

    if feasible_counts:

        top_feasible_bitstring = max(
            feasible_counts,
            key=feasible_counts.get
        )

        selected_values = decode_bitstring(
            top_feasible_bitstring
        )

        portfolio = evaluate_portfolio(
            selected_values,
            expected_returns,
            covariance_matrix,
            risk_weight
        )

        top_feasible_probability = (
            feasible_counts[top_feasible_bitstring]
            / total_shots
        )

        feasible_portfolio_results = []

        for bitstring, count in feasible_counts.items():

            selection = decode_bitstring(bitstring)

            metrics = evaluate_portfolio(
                selection,
                expected_returns,
                covariance_matrix,
                risk_weight
            )

            feasible_portfolio_results.append({
                "bitstring": bitstring,
                "count": count,
                "probability": count / total_shots,
                **metrics
            })

    else:

        top_feasible_bitstring = None
        top_feasible_probability = 0.0

        selected_values = np.zeros(
            NUMBER_OF_STOCKS,
            dtype=int
        )

        portfolio = None
        feasible_portfolio_results = []

    return {
        "total_shots": total_shots,
        "feasible_shots": feasible_shots,
        "infeasible_shots": (
            total_shots - feasible_shots
        ),
        "feasibility_rate": feasibility_rate,
        "top_feasible_bitstring": (
            top_feasible_bitstring
        ),
        "top_feasible_probability": (
            top_feasible_probability
        ),
        "selection_vector": selected_values.tolist(),
        "portfolio_metrics": portfolio,
        "feasible_portfolios": (
            feasible_portfolio_results
        )
    }


# --------------------------------------------------
# 8. QAOA SOLVER
# --------------------------------------------------

def solve_qaoa(
    expected_returns,
    covariance_matrix,
    risk_weight,
    simulation_type="statevector",
    initial_parameters=None
):

    global CONVERGENCE_RECORDS

    if simulation_type not in [
        "statevector",
        "noisy"
    ]:
        raise ValueError(
            "simulation_type must be "
            "'statevector' or 'noisy'."
        )

    hamiltonians = build_normalized_hamiltonians(
        expected_returns,
        covariance_matrix,
        risk_weight
    )

    hamiltonian = hamiltonians[
        "combined_hamiltonian"
    ]

    pass_manager = None

    if simulation_type == "statevector":

        sampler = create_statevector_sampler()

    else:

        sampler, pass_manager = create_noisy_sampler()

    circuit, parameter_order = prepare_qaoa_circuit(
        hamiltonian,
        pass_manager
    )

    energy_values = np.real(
        np.diag(hamiltonian.to_matrix())
    )

    if initial_parameters is None:

        initial_parameters = np.full(
            4,
            0.1,
            dtype=float
        )

    initial_parameters = np.asarray(
        initial_parameters,
        dtype=float
    )

    if initial_parameters.shape != (4,):
        raise ValueError(
            "Exactly four initial QAOA parameters are required."
        )

    evaluation_count = 0

    def objective_function(parameters):

        nonlocal evaluation_count

        evaluation_count += 1

        bound_circuit = circuit.assign_parameters(
            dict(zip(parameter_order, parameters))
        )

        counts = get_measurement_counts(
            sampler,
            bound_circuit
        )

        energy = calculate_sampled_energy(
            counts,
            energy_values
        )

        CONVERGENCE_RECORDS.append({
            "simulation_type": simulation_type,
            "risk_weight": float(risk_weight),
            "evaluation": evaluation_count,
            "objective_value": energy
        })

        return energy

    optimization_result = minimize(
        objective_function,
        initial_parameters,
        method="COBYLA",
        options={
            "maxiter": MAX_ITERATIONS,
            "rhobeg": 0.5,
            "tol": 1e-4
        }
    )

    optimal_parameters = np.asarray(
        optimization_result.x,
        dtype=float
    )

    optimized_circuit = circuit.assign_parameters(
        dict(zip(parameter_order, optimal_parameters))
    )

    final_counts = get_measurement_counts(
        sampler,
        optimized_circuit
    )

    measurement_analysis = analyze_measurements(
        final_counts,
        energy_values,
        expected_returns,
        covariance_matrix,
        risk_weight
    )

    selected_values = np.asarray(
        measurement_analysis["selection_vector"],
        dtype=int
    )

    portfolio_metrics = measurement_analysis[
        "portfolio_metrics"
    ]

    if portfolio_metrics is not None:

        selected_stocks = portfolio_metrics[
            "stock_names"
        ]

        original_objective = portfolio_metrics[
            "objective_value"
        ]

        selected_portfolio_return = portfolio_metrics[
            "expected_return"
        ]

        selected_portfolio_risk = portfolio_metrics[
            "risk"
        ]

        selected_portfolio_volatility = portfolio_metrics[
            "volatility"
        ]

    else:

        selected_stocks = []
        original_objective = None
        selected_portfolio_return = None
        selected_portfolio_risk = None
        selected_portfolio_volatility = None

    return {
        "risk_weight": float(risk_weight),
        "simulation_type": simulation_type,

        "selected_stocks": selected_stocks,
        "selection_vector": selected_values.tolist(),
        "number_selected": int(selected_values.sum()),

        "objective_value": original_objective,
        "hamiltonian_energy": float(
            optimization_result.fun
        ),

        "expected_return": selected_portfolio_return,
        "risk": selected_portfolio_risk,
        "volatility": selected_portfolio_volatility,

        "is_feasible": bool(
            selected_values.sum() == TARGET_STOCKS
        ),

        "qaoa_depth": QAOA_REPS,
        "number_of_parameters": len(parameter_order),
        "optimal_parameters": optimal_parameters.tolist(),

        "optimizer_success": bool(
            optimization_result.success
        ),
        "optimizer_message": str(
            optimization_result.message
        ),
        "optimizer_evaluations": int(
            optimization_result.nfev
        ),

        "shots": SHOTS,

        "measurement_counts": final_counts,
        "total_shots": measurement_analysis["total_shots"],
        "feasible_shots": measurement_analysis["feasible_shots"],
        "infeasible_shots": measurement_analysis["infeasible_shots"],
        "feasibility_rate": measurement_analysis["feasibility_rate"],

        "top_feasible_bitstring": (
            measurement_analysis["top_feasible_bitstring"]
        ),

        "top_feasible_probability": (
            measurement_analysis["top_feasible_probability"]
        ),

        "feasible_portfolios": (
            measurement_analysis["feasible_portfolios"]
        ),

        "risk_scale": hamiltonians["risk_scale"],
        "return_scale": hamiltonians["return_scale"]
    }


# --------------------------------------------------
# 9. SAVE CONVERGENCE HISTORY
# --------------------------------------------------

def save_convergence_history(simulation_type):

    dataframe = pd.DataFrame(
        CONVERGENCE_RECORDS
    )

    if dataframe.empty:

        print(
            f"No convergence data recorded for {simulation_type}."
        )

        return

    dataframe = dataframe[
        dataframe["simulation_type"] == simulation_type
    ]

    output_file = (
        RESULTS_DIR /
        f"qaoa_convergence_{simulation_type}.csv"
    )

    dataframe.to_csv(
        output_file,
        index=False
    )

    print("\nConvergence history saved:")
    print(output_file)


# --------------------------------------------------
# 10. GENERATE CONVERGENCE GRAPH
# --------------------------------------------------

def plot_qaoa_convergence():

    statevector_file = (
        RESULTS_DIR /
        "qaoa_convergence_statevector.csv"
    )

    noisy_file = (
        RESULTS_DIR /
        "qaoa_convergence_noisy.csv"
    )

    dataframes = []

    if statevector_file.exists():
        dataframes.append(
            pd.read_csv(statevector_file)
        )

    if noisy_file.exists():
        dataframes.append(
            pd.read_csv(noisy_file)
        )

    if not dataframes:
        print("No convergence data available.")
        return

    all_data = pd.concat(
        dataframes,
        ignore_index=True
    )

    selected_data = all_data[
        np.isclose(
            all_data["risk_weight"],
            0.5
        )
    ]

    if selected_data.empty:
        print(
            "No convergence data for risk weight 0.5."
        )
        return

    plt.figure(figsize=(10, 6))

    for simulation_type in [
        "statevector",
        "noisy"
    ]:

        simulation_data = selected_data[
            selected_data["simulation_type"]
            == simulation_type
        ].sort_values("evaluation")

        if simulation_data.empty:
            continue

        plt.plot(
            simulation_data["evaluation"],
            simulation_data["objective_value"],
            marker="o",
            markersize=3,
            linewidth=2,
            label=simulation_type.capitalize()
        )

    plt.title(
        "QAOA Convergence Analysis (Risk Weight = 0.5)",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Optimizer Function Evaluation")
    plt.ylabel("Sampled Hamiltonian Energy")

    plt.grid(
        True,
        linestyle="--",
        alpha=0.5
    )

    plt.legend()
    plt.tight_layout()

    output_file = (
        GRAPHS_DIR /
        "qaoa_convergence.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nQAOA convergence graph saved:")
    print(output_file)


# --------------------------------------------------
# 11. RISK-WEIGHT SWEEP WITH WARM START
# --------------------------------------------------

def run_risk_weight_sweep(
    expected_returns,
    covariance_matrix,
    simulation_type="statevector"
):

    global CONVERGENCE_RECORDS

    CONVERGENCE_RECORDS = []

    results = []

    previous_parameters = np.full(
        4,
        0.1,
        dtype=float
    )

    print("\nStarting QAOA risk-weight sweep...")
    print("Data source:", DATA_SOURCE)
    print("Simulation:", simulation_type)
    print("QAOA depth:", QAOA_REPS)
    print("Number of parameters: 4")
    print("Measurement shots:", SHOTS)
    print("Warm-starting: Enabled")

    for risk_weight in RISK_WEIGHTS:

        print(
            f"\nOptimizing risk weight: {risk_weight:.1f}"
        )

        result = solve_qaoa(
            expected_returns,
            covariance_matrix,
            risk_weight,
            simulation_type,
            initial_parameters=previous_parameters
        )

        results.append(result)

        previous_parameters = np.asarray(
            result["optimal_parameters"],
            dtype=float
        )

        print(
            "Selected stocks:",
            result["selected_stocks"]
        )

        print(
            "Top feasible bitstring:",
            result["top_feasible_bitstring"]
        )

        print(
            "Objective value:",
            result["objective_value"]
        )

        print(
            "Feasible measurement shots:",
            f"{result['feasibility_rate']:.2f}%"
        )

        print(
            "Feasible:",
            result["is_feasible"]
        )

    save_convergence_history(simulation_type)

    plot_qaoa_convergence()

    return results


# --------------------------------------------------
# 12. MODULE TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 55)
    print("MULTI-OBJECTIVE QAOA SOLVER")
    print("=" * 55)

    print("Data source:", DATA_SOURCE)
    print("Output directory:", OUTPUT_DIR)

    print("QAOA circuit: QAOAAnsatz")
    print("QAOA depth:", QAOA_REPS)
    print("Number of parameters: 4")
    print("Optimizer: COBYLA")
    print("Maximum optimizer iterations:", MAX_ITERATIONS)
    print("Measurement shots:", SHOTS)
    print("Risk weights:", RISK_WEIGHTS.tolist())

    print("Statevector simulation: Ready")
    print("Noisy Aer simulation: Ready")
    print("Warm-starting: Enabled")
    print("Shot-level feasibility analysis: Enabled")
    print("Feasible outcome post-selection: Enabled")

    print("=" * 55)
