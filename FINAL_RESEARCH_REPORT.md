Quantum Multi-Objective Portfolio Optimization

Abstract

This project investigates multi-objective portfolio optimization using classical exact optimization and quantum optimization techniques. Six synthetic financial asset price series generated using Qiskit Finance were used to evaluate portfolio selection under different risk preferences.

The project implements three optimization approaches: Classical Exact Enumeration, Statevector QAOA, and Noisy QAOA. The objective is to select exactly three assets from six while balancing expected return and portfolio risk.

Pareto frontier analysis and hypervolume benchmarking are used to evaluate the performance of the three methods. The experimental results show that Noisy QAOA achieved 96.69% hypervolume recovery compared with the classical exact reference, while Statevector QAOA achieved 27.32%.

These findings demonstrate the experimental performance of the implemented approaches for this synthetic six-asset problem. They do not establish quantum advantage or computational speedup.

1. Introduction

Portfolio optimization is an important financial optimization problem involving the selection of assets to achieve a desirable balance between expected return and investment risk.

Classical optimization techniques can evaluate possible asset combinations and identify optimal solutions. Quantum optimization algorithms offer an alternative approach for exploring combinatorial optimization problems.

The Quantum Approximate Optimization Algorithm (QAOA) is a variational quantum algorithm designed for combinatorial optimization.

This project implements a multi-objective portfolio optimization framework using classical exact enumeration and QAOA-based approaches. The experimental framework compares their portfolio selections, financial metrics, Pareto frontiers, and hypervolume values.

2. Project Objectives

The primary objectives are:

Generate six synthetic asset price series using Qiskit Finance.

Implement classical exact portfolio optimization.

Implement statevector-based QAOA.

Implement noisy QAOA using an Aer simulator.

Select exactly three assets from six.

Evaluate portfolios under different risk preferences.

Compare Pareto frontiers using a common reference point.

Validate selection vectors, asset names, financial metrics, and feasibility.

Analyze the experimental performance of all three methods.

3. Dataset and Experimental Setup

3.1 Dataset Description

The project uses six synthetic financial asset price series generated using Qiskit Finance.

Parameter

Value

Number of assets

6

Price observations

252

Daily return observations

251

Random seed

3

Total possible combinations

64

Feasible combinations

20

Required selected assets

3

The six assets are:

SYNTH_1

SYNTH_2

SYNTH_3

SYNTH_4

SYNTH_5

SYNTH_6

The fixed random seed ensures reproducibility of the synthetic data generation process.

3.2 Dataset Validation

The generated dataset was checked for:

Positive asset prices.

Finite numerical values.

Correct daily return calculations.

Covariance matrix symmetry.

Positive semidefiniteness of the covariance matrix.

The minimum covariance eigenvalue was approximately 0.023459, indicating that the covariance matrix passed the positive semidefinite validation.

Dataset limitation: These are synthetic experimental financial data, not actual historical stock-market observations. The results should not be interpreted as real investment performance.

4. Mathematical Formulation

4.1 Portfolio Selection

A binary selection vector represents the selected assets:

[
x=(x_1,x_2,x_3,x_4,x_5,x_6)
]

where:

[
x_i\in{0,1}
]

A value of 1 indicates that an asset is selected, while 0 indicates that it is not selected.

The portfolio must contain exactly three assets:

[
\sum_{i=1}^{6}x_i=3
]

The total number of possible combinations is:

[
2^6=64
]

The number of feasible portfolios is:

[
\binom{6}{3}=20
]

4.2 Objective Function

The portfolio optimization objective is:

[
f(x)=w x^T\Sigma x-(1-w)mu^Tx
]

where:

(x) represents the binary selection vector.

(\Sigma) represents the covariance matrix.

(\mu) represents expected asset returns.

(w) represents the risk preference parameter.

The risk-weight parameter was evaluated from 0.0 to 1.0 in increments of 0.1.
For quantum optimization, the risk and negative-return components are normalized separately before being combined into the QAOA Hamiltonian. This balances the scales of the two objective components while preserving the minimization objective.

4.3 Financial Performance Metrics

Expected portfolio return

[
R_p=\mu^Tx
]

Portfolio variance

[
\sigma_p^2=x^T\Sigma x
]

Portfolio volatility

[
\sigma_p=\sqrt{x^T\Sigma x}
]

Sharpe ratio

[
S_p=\frac{R_p-r_f}{\sigma_p}
]

where the risk-free rate used in the project is:

[
r_f=0.02
]

Metric interpretation: The selection vector is binary and identifies which assets are selected. The formulation does not normalize the selected assets into conventional capital allocation weights. Accordingly, the calculated return and volatility are based on the implemented selection-vector formulation.

5. Optimization Methodology

5.1 Classical Exact Enumeration

The classical exact approach evaluates all 64 binary combinations.

Only portfolios satisfying the three-asset cardinality constraint are considered feasible.

All 20 feasible portfolios are evaluated using expected return, variance, volatility, and Sharpe ratio.

The optimal portfolio is identified for each risk-weight value.

5.2 Statevector QAOA

The Statevector QAOA implementation uses:

QAOAAnsatz.

Circuit depth (p=2).

Four variational parameters.

COBYLA classical optimizer.

StatevectorSampler.

Warm-starting across risk-weight experiments.

The algorithm samples candidate binary solutions and evaluates their feasibility and financial performance.

The optimization uses the COBYLA optimizer with a maximum of 100 iterations and a tolerance of 0.0001.

The StatevectorSampler uses 4096 measurement shots and a fixed random seed of 42.

The QAOA circuit uses p = 2, corresponding to four variational parameters. The optimized parameters from each risk-weight experiment are used to initialize the next experiment, enabling warm-starting across the 11 risk-weight values.


5.3 Noisy QAOA

Noisy QAOA is implemented using the Qiskit Aer simulator.

The simulation includes:

Noise or experiment parameter

Value

CX depolarizing error

1.5%

Readout error

3%

Measurement shots

4096

QAOA depth

2

The noisy experiment evaluates how simulated hardware noise affects portfolio selection and feasible measurement outcomes.

5.4 Hamiltonian Construction and Normalization

The portfolio optimization problem is converted into a Quadratic Unconstrained Binary Optimization (QUBO) formulation.

The risk and expected-return components are normalized using their maximum absolute objective values across the 20 feasible portfolios. This ensures that both objective components are placed on comparable scales before combination.

The combined Hamiltonian is:

H(w) = w H_risk_normalized + (1-w) H_return_normalized + H_penalty

The exact cardinality constraint is enforced using the penalty function:

H_penalty = A(Σx_i - 3)²

where A = 10 is the penalty strength and x_i represents the binary asset-selection variable.

This penalty discourages solutions that select a number of assets other than three.

The binary variables are mapped to Pauli-Z operators to construct the quantum Hamiltonian used by QAOA.

6. Experimental Results and Benchmarking

6.1 Classical and Quantum Performance Comparison

The following table summarizes the average financial metrics across the 11 risk-weight experiments.

Method

Average return

Average volatility

Classical Exact

0.921248

0.599022

Statevector QAOA

0.335677

0.626633

Noisy QAOA

0.705897

0.697383

The classical exact method achieved the highest average return and lowest average volatility among the three methods in this experiment.

Noisy QAOA achieved a higher average return than Statevector QAOA, but also produced higher average volatility.

6.2 Pareto Frontier Analysis

Pareto optimization considers two competing objectives:

Minimize portfolio volatility.

Maximize expected portfolio return.

A portfolio is Pareto-optimal when no other feasible portfolio improves one objective without worsening the other.

The number of Pareto frontier points obtained was:

Method

Frontier points

Classical Exact

5

Statevector QAOA

2

Noisy QAOA

4

Combined QAOA

4

The classical exact method produced the largest individual Pareto frontier in this experiment.

6.3 Hypervolume Benchmarking

Hypervolume measures the objective-space region dominated by a Pareto frontier relative to a common reference point.

The project uses the following common reference point:

Parameter

Value

Reference volatility

1.1407495781

Reference return

0.0399197284

The objective directions are identical for all three methods:

Minimize volatility.

Maximize expected portfolio return.

The experimental hypervolume results are:

Method

Hypervolume

Recovery

Classical Exact

0.624685

100.00%

Statevector QAOA

0.170668

27.32%

Noisy QAOA

0.603997

96.69%

Noisy QAOA achieved approximately 96.69% of the classical exact hypervolume.

Statevector QAOA achieved approximately 27.32%.

These values indicate relative Pareto-front coverage under the selected reference point. They do not indicate quantum speedup or quantum computational advantage.

6.4 Statevector and Noisy QAOA Comparison at Risk Weight 0.5

Both QAOA approaches were evaluated using 4096 measurement shots at risk weight 0.5.

Metric | Statevector QAOA | Noisy QAOA
---|---:|---:
Selected assets | SYNTH_1, SYNTH_2, SYNTH_4 | SYNTH_2, SYNTH_3, SYNTH_5
Expected return | 0.369937 | 1.322421
Volatility | 0.628863 | 0.870883
Sharpe ratio | 0.556459 | 1.495517
Feasible measurements | 2943 | 1094
Feasibility rate | 71.85% | 26.71%
Shots | 4096 | 4096

The noisy simulation produced a lower feasibility rate than the statevector simulation. The two approaches also selected different portfolios.

Although the noisy QAOA result had a higher Sharpe ratio in this particular experiment, this single comparison does not establish that noisy QAOA is generally superior. The result illustrates the effects of measurement noise and sampling variability on portfolio selection.

7. Visual Analysis

The following visualizations present the experimental results and analysis of the portfolio optimization framework.

![Portfolio Composition Across All 11 Risk Preferences](outputs/qiskit_finance/graphs/portfolio_composition_by_risk_weight.png)


7.1 Pareto Frontier Comparison

This graph compares the risk-return trade-offs achieved by classical exact optimization, Statevector QAOA, and Noisy QAOA.

![Pareto Frontier Comparison](outputs/qiskit_finance/graphs/pareto_frontier.png)



7.2 QAOA Convergence Analysis

This graph presents the optimization convergence behavior during the QAOA variational optimization process. The convergence data records objective-function evaluations performed by the COBYLA optimizer.

The optimization trace illustrates how objective values change during parameter optimization. Because the algorithm uses finite-shot sampling, individual measured objective values may fluctuate and are not necessarily expected to decrease monotonically.

![QAOA Convergence](outputs/qiskit_finance/graphs/qaoa_convergence.png)



7.3 Classical and Quantum Method Comparison

This graph compares the experimental performance of classical exact optimization, Statevector QAOA, and Noisy QAOA.

![Classical and Quantum Comparison](outputs/qiskit_finance/graphs/classical_quantum_comparison.png)




7.4 Asset Correlation Heatmap

This heatmap illustrates the correlation relationships among the six synthetic assets and helps analyze their return dependencies.

![Asset Correlation Heatmap](outputs/qiskit_finance/graphs/asset_correlation_heatmap.png)



7.5 Optimal Portfolio Allocation

This graph presents the selected portfolio assets using an assumed equal allocation of approximately 33.33% per asset. The QUBO formulation selects assets but does not independently optimize capital allocation weights.

![Optimal Portfolio Allocation](outputs/qiskit_finance/graphs/optimal_portfolio_allocation.png)



8. End-to-End Validation

The final pipeline includes consistency checks to verify the experimental results.

The following checks were completed:

Validation of six-bit binary selection vectors.

Verification of selected asset names.

Validation of the exactly-three-assets constraint.

Comparison of quantum-generated portfolio metrics with classical calculations.

Validation of feasible portfolio selections.

Pareto frontier consistency checks.

Common reference point validation for hypervolume calculations.

Generation of experiment result CSV files.

The final pipeline completed successfully, and the portfolio consistency checks passed.

9. Limitations

The project has several limitations:

Synthetic dataset: The experiments use synthetic financial data rather than actual historical stock-market data.

Small asset universe: Only six assets are considered.

Simulation environment: The quantum experiments use simulators rather than physical quantum hardware.

Optimization variability: QAOA results depend on variational parameters, optimization behavior, and measurement sampling.

Noise effects: Simulated noise can reduce feasible measurement rates and affect solution quality.

Classical baseline: Exact enumeration is practical for this small problem and provides a strong reference solution.

Hypervolume dependency: Hypervolume results depend on objective directions and the chosen reference point.

Capital allocation: The QUBO formulation selects assets but does not optimize continuous capital weights.

No quantum advantage claim: The experiments do not demonstrate computational speedup or quantum advantage.

10. Future Scope

The project can be extended in several directions:

Increase the number of assets.

Evaluate real historical financial datasets.

Investigate improved QAOA parameter optimization strategies.

Explore alternative QAOA circuit depths.

Apply noise mitigation techniques.

Compare against additional classical optimization algorithms.

Investigate continuous portfolio weight optimization.

Test on available physical quantum hardware.

11. Conclusion

This project successfully implements a multi-objective portfolio optimization framework using classical exact enumeration, Statevector QAOA, and Noisy QAOA.

The experiments use six synthetic asset price series generated using Qiskit Finance with a fixed random seed and 252 price observations.

The classical exact method achieved a hypervolume of 0.624685 and served as the reference solution.

Noisy QAOA achieved a hypervolume of 0.603997, corresponding to 96.69% recovery relative to the classical reference. Statevector QAOA achieved 0.170668, corresponding to 27.32% recovery.

The results show that Noisy QAOA achieved competitive Pareto-front coverage in this particular synthetic six-asset experiment. However, classical exact enumeration remained the strongest reference method.

The project provides an experimental foundation for studying quantum optimization approaches to multi-objective portfolio selection and highlights the importance of feasibility validation, noise analysis, and fair classical benchmarking.

12. Final Project Outcome

The implementation successfully completed:

Synthetic financial data generation.

Classical exact portfolio optimization.

Statevector QAOA experiments.

Noisy QAOA experiments.

Financial metric calculations.

Pareto frontier analysis.

Common-reference hypervolume benchmarking.

End-to-end result consistency validation.

Generation of experimental result CSV files.

Generation of six project visualization files.

The final report documents the experimental methodology, measured results, benchmark comparisons, limitations, and future research directions.
