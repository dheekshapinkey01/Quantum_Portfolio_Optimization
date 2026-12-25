\# Quantum Multi-Objective Portfolio Optimization



\## Project Overview



This project investigates multi-objective portfolio optimization using classical exact enumeration and quantum optimization techniques.



Six synthetic financial assets generated using Qiskit Finance are used to evaluate portfolio selection under different risk preferences.



The objective is to select exactly three assets while balancing expected return and portfolio risk.



\## Optimization Methods



1\. Classical Exact Enumeration

2\. Statevector QAOA

3\. Noisy QAOA



\## Dataset



\- Data source: Qiskit Finance

\- Number of assets: 6

\- Price observations: 252

\- Daily return observations: 251

\- Random seed: 3



\## Methodology



\- Risk-return objective formulation

\- QUBO Hamiltonian construction

\- Cardinality constraint enforcement

\- Hamiltonian normalization

\- QAOA with p = 2

\- COBYLA optimization

\- Risk-weight experiments from 0.0 to 1.0

\- Ideal and noisy simulation comparison

\- Pareto frontier and hypervolume analysis



\## Project Structure



\- `src/` – Source code

\- `data/` – Financial datasets

\- `outputs/` – Experimental results and graphs

\- `main.py` – Main execution script

\- `app.py` – Application interface

\- `FINAL\_RESEARCH\_REPORT.md` – Detailed research report

\- `requirements.txt` – Python dependencies



\## Results



The project compares classical and quantum optimization results using feasibility rate, expected return, volatility, Sharpe ratio, Pareto frontier, and hypervolume.



The classical exact method provides the reference baseline for evaluating the quantum approaches.



\## Limitations



The quantum optimization results do not demonstrate quantum advantage or computational speedup. Results are based on simulation and synthetic financial data.



\## Future Scope



\- Testing on real financial datasets

\- Improving QAOA optimization performance

\- Evaluating additional noise models

\- Exploring execution on quantum hardware

