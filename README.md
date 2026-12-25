# Project 22: Quantum Multi-Objective Portfolio Optimization

**Quantum Computing Virtual Internship · Qiskit Finance · Classical and Quantum Optimization**

Can a quantum optimization algorithm balance financial returns and portfolio risk while selecting a fixed number of assets? This project investigates that question by comparing classical exact enumeration with Statevector QAOA and Noisy QAOA.

The optimization problem selects **exactly three assets from six available assets** while studying the trade-off between expected financial return and portfolio risk across eleven risk preferences.

## Project Overview

The project implements and evaluates three optimization approaches:

- **Classical Exact Enumeration** – evaluates all possible binary asset-selection combinations and identifies the optimal feasible portfolios.
- **Statevector QAOA** – uses a quantum approximate optimization algorithm with an ideal statevector simulation.
- **Noisy QAOA** – evaluates QAOA under simulated quantum noise, including gate and readout errors.

The approaches are compared using financial performance, feasibility rates, Pareto frontiers, and hypervolume analysis.

## Run the project

Clone the repository:

```bash
git clone https://github.com/dheekshapinkey01/Quantum_Portfolio_Optimization.git
cd Quantum_Portfolio_Optimization
```

Create and activate a Python virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the optimization workflow:

```bash
python main.py
```

Launch the interactive dashboard:

```bash
python -m streamlit run app.py
```

The dashboard provides Overview, Visualizations, Results, and Dataset sections.

**Note:** The project uses the prepared Qiskit Finance dataset. The main workflow reads the existing dataset rather than requiring a new market-data download.

## Research Objectives

1. Investigate the trade-off between expected financial return and portfolio risk.
2. Formulate the fixed-cardinality portfolio problem as a QUBO.
3. Construct normalized quantum Hamiltonians.
4. Compare classical exact enumeration and quantum optimization.
5. Evaluate ideal and noisy QAOA performance.
6. Analyze Pareto frontiers and hypervolume across eleven risk preferences.

## Dataset

The project uses synthetic financial data generated through Qiskit Finance.

| Property | Description |
|---|---|
| Data source | Qiskit Finance RandomDataProvider |
| Number of assets | 6 |
| Price observations | 252 |
| Daily return observations | 251 |
| Selected assets | Exactly 3 |
| Random seed | 3 |
| Risk preferences | 11 (0.0 to 1.0, step 0.1) |

The dataset includes:

- Stock prices
- Daily returns
- Expected returns
- Covariance matrix
- Simulation parameters

The prepared files are stored in `data/qiskit_finance/`.

## Optimization Methodology

### 1. Financial Data Processing

Generate synthetic asset-price data and calculate daily returns, expected returns, and covariance.

### 2. QUBO Formulation

Construct a Quadratic Unconstrained Binary Optimization model that combines portfolio return, portfolio risk, and a cardinality penalty.

The cardinality constraint enforces selection of exactly three assets:

\[
\sum_{i=1}^{6}x_i=3,\qquad x_i\in\{0,1\}
\]

### 3. Classical Exact Enumeration

Evaluate all \(2^6=64\) possible binary combinations. Only 20 combinations satisfy the exactly-three-assets constraint.

### 4. Statevector QAOA

Run QAOA using an ideal statevector simulation and evaluate the measured candidate portfolios.

### 5. Noisy QAOA

Run QAOA using a noisy quantum simulator to investigate the impact of gate and readout errors on optimization performance.

### 6. Multi-Objective Evaluation

Repeat the optimization for eleven risk preferences and compare the resulting portfolios using Pareto-frontier and hypervolume analysis.

## Results and Performance

### Hypervolume Comparison

| Optimization method | Hypervolume | Relative performance |
|---|---:|---:|
| Classical Exact Enumeration | 0.624685 | 100% |
| Statevector QAOA | 0.170668 | 27.32% |
| Noisy QAOA | 0.603997 | 96.69% |

The classical exact method provides the reference result. Noisy QAOA achieves a hypervolume close to the classical reference in this experiment, while Statevector QAOA produces a smaller hypervolume.

These results are specific to the selected dataset, QAOA configuration, and simulation settings.

### Pareto Frontier Comparison

| Method | Pareto portfolios |
|---|---:|
| Classical Exact | 5 |
| Statevector QAOA | 2 |
| Noisy QAOA | 4 |

The Pareto analysis identifies non-dominated portfolios based on expected return and risk.

### Feasibility

The optimization enforces a fixed portfolio size of three assets. Quantum measurement outcomes are evaluated for feasibility, and portfolios that do not satisfy the cardinality requirement are excluded from feasible portfolio comparisons.

## Visual Results and Evidence

The project generates six principal research visualizations.

### 1. Portfolio Composition Across Risk Preferences

![Portfolio Composition Across All 11 Risk Preferences](outputs/qiskit_finance/graphs/portfolio_composition_by_risk_weight.png)

Shows how selected assets change across the eleven risk preferences.

### 2. Pareto Frontier

![Pareto Frontier Comparison](outputs/qiskit_finance/graphs/pareto_frontier.png)

Compares the risk-return trade-off across classical and quantum optimization methods.

### 3. QAOA Convergence

![QAOA Convergence](outputs/qiskit_finance/graphs/qaoa_convergence.png)

Illustrates the optimization convergence behavior during QAOA execution.

### 4. Classical and Quantum Comparison

![Classical and Quantum Comparison](outputs/qiskit_finance/graphs/classical_quantum_comparison.png)

Presents the comparative performance of classical and quantum approaches.

### 5. Asset Correlation

![Asset Correlation Heatmap](outputs/qiskit_finance/graphs/asset_correlation_heatmap.png)

Displays relationships between the six synthetic financial assets.

### 6. Optimal Portfolio Allocation

![Optimal Portfolio Allocation](outputs/qiskit_finance/graphs/optimal_portfolio_allocation.png)

Visualizes the asset allocation of the selected optimal portfolio.

## Project Structure

```text
Quantum_Portfolio_Optimization/
│
├── app.py
├── main.py
├── README.md
├── FINAL_RESEARCH_REPORT.md
├── requirements.txt
├── test_environment.py
├── plot_portfolio_composition.py
│
├── src/
│   ├── market_data.py
│   ├── qiskit_finance_data.py
│   ├── synthetic_data.py
│   ├── portfolio_qubo.py
│   ├── mo_qaoa_solver.py
│   ├── pareto_analyzer.py
│   └── portfolio_visualizations.py
│
├── data/
│   ├── qiskit_finance/
│   └── synthetic/
│
└── outputs/
    └── qiskit_finance/
        ├── graphs/
        └── results/
```

## Interactive Dashboard

The Streamlit dashboard provides an interactive interface to explore the research results.

- **Overview:** Research objectives and optimization workflow.
- **Visualizations:** Six research graphs.
- **Results:** Selectable CSV result files and portfolio tables.
- **Dataset:** Selectable financial datasets and their contents.

## Limitations

- The financial dataset is synthetic and does not represent actual investment-market performance.
- QAOA results depend on circuit depth, optimizer settings, sampling, and simulation conditions.
- Noisy simulations approximate selected quantum hardware errors.
- The experiments do not demonstrate a quantum advantage over classical optimization.
- Results should not be interpreted as investment recommendations.

## Future Scope

- Evaluate the optimization framework with historical market data.
- Investigate larger asset universes and portfolio sizes.
- Explore alternative QAOA circuit configurations and optimizers.
- Study different noise models and error-mitigation techniques.
- Investigate execution on real quantum hardware.

## References and Technologies

- [Qiskit](https://github.com/Qiskit/qiskit)
- [Qiskit Finance](https://github.com/qiskit-community/qiskit-finance)
- [Qiskit Optimization](https://github.com/qiskit-community/qiskit-optimization)
- [Qiskit Aer](https://github.com/Qiskit/qiskit-aer)
- [Streamlit](https://streamlit.io/)
- [NumPy](https://numpy.org/)
- [Pandas](https://pandas.pydata.org/)
- [SciPy](https://scipy.org/)
- [Matplotlib](https://matplotlib.org/)
- [Seaborn](https://seaborn.pydata.org/)

---

**Project 22 – Quantum Multi-Objective Portfolio Optimization**

*Classical Exact Enumeration · Statevector QAOA · Noisy QAOA*