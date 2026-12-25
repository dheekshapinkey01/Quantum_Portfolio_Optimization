
from pathlib import Path

import pandas as pd
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "qiskit_finance"
GRAPH_DIR = OUTPUT_DIR / "graphs"
RESULT_DIR = OUTPUT_DIR / "results"
DATA_DIR = BASE_DIR / "data" / "qiskit_finance"

st.set_page_config(
    page_title="Quantum Portfolio Optimization",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("Quantum Multi-Objective Portfolio Optimization")

st.markdown(
    """
    An interactive research dashboard comparing
    Classical Exact Enumeration, Statevector QAOA,
    and Noisy QAOA.
    """
)

st.divider()

# --------------------------------------------------
# PROJECT OVERVIEW
# --------------------------------------------------

st.header("Project Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Financial Assets", "6")
col2.metric("Selected Assets", "3")
col3.metric("Risk Weight Experiments", "11")
col4.metric("QAOA Circuit Depth Parameter", "p = 2")

st.markdown(
    """
    **Optimization techniques**
    - Classical Exact Enumeration
    - Statevector QAOA
    - Noisy QAOA

    **Dataset:** Six synthetic financial assets generated
    using Qiskit Finance.
    """
)

st.divider()

# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

overview_tab, graphs_tab, results_tab, data_tab = st.tabs(
    ["Overview", "Visualizations", "Results", "Dataset"]
)

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

with overview_tab:
    st.subheader("Research Objectives")

    st.write(
        """
        This project investigates the trade-off between
        expected financial return and portfolio risk.

        The optimization problem selects exactly three assets
        from six available assets.

        Classical and quantum optimization approaches are
        evaluated using financial performance metrics,
        feasibility rates, Pareto frontiers, and hypervolume.
        """
    )

    st.subheader("Optimization Workflow")

    st.markdown(
        """
        1. Generate synthetic financial data using Qiskit Finance.
        2. Calculate expected returns and covariance.
        3. Construct the QUBO formulation.
        4. Build normalized quantum Hamiltonians.
        5. Perform classical exact enumeration.
        6. Run Statevector and Noisy QAOA.
        7. Compare results across 11 risk preferences.
        8. Evaluate Pareto frontiers and hypervolume.
        """
    )

# --------------------------------------------------
# VISUALIZATIONS
# --------------------------------------------------

with graphs_tab:
    st.subheader("Research Visualizations")

    graphs = [
        (
            "Pareto Frontier Comparison",
            "pareto_frontier.png"
        ),
        (
            "Portfolio Composition Across Risk Preferences",
            "portfolio_composition_by_risk_weight.png"
        ),
        (
            "QAOA Convergence",
            "qaoa_convergence.png"
        ),
        (
            "Classical and Quantum Comparison",
            "classical_quantum_comparison.png"
        ),
        (
            "Asset Correlation Heatmap",
            "asset_correlation_heatmap.png"
        ),
        (
            "Optimal Portfolio Allocation",
            "optimal_portfolio_allocation.png"
        ),
    ]

    for title, filename in graphs:
        image_path = GRAPH_DIR / filename

        st.subheader(title)

        if image_path.exists():
            st.image(str(image_path), use_container_width=True)
        else:
            st.warning(f"Visualization not found: {filename}")

# --------------------------------------------------
# RESULTS
# --------------------------------------------------

with results_tab:
    st.subheader("Experimental Results")

    if RESULT_DIR.exists():
        csv_files = sorted(RESULT_DIR.glob("*.csv"))

        if csv_files:
            selected_file = st.selectbox(
                "Select an experimental result",
                csv_files,
                format_func=lambda path: path.name
            )

            try:
                df = pd.read_csv(selected_file)

                st.write(f"File: {selected_file.name}")
                st.write(f"Rows: {len(df)} | Columns: {len(df.columns)}")
                st.dataframe(df, use_container_width=True)

                st.download_button(
                    "Download CSV",
                    data=selected_file.read_bytes(),
                    file_name=selected_file.name,
                    mime="text/csv"
                )

            except Exception as error:
                st.error(f"Unable to read results: {error}")
        else:
            st.warning("No result CSV files found.")
    else:
        st.warning("Results directory not found.")

# --------------------------------------------------
# DATASET
# --------------------------------------------------

with data_tab:
    st.subheader("Financial Dataset")

    if DATA_DIR.exists():
        dataset_files = sorted(DATA_DIR.glob("*.csv"))

        if dataset_files:
            selected_dataset = st.selectbox(
                "Select a dataset",
                dataset_files,
                format_func=lambda path: path.name
            )

            try:
                dataset = pd.read_csv(selected_dataset)

                st.write(f"Dataset: {selected_dataset.name}")
                st.dataframe(dataset, use_container_width=True)

            except Exception as error:
                st.error(f"Unable to read dataset: {error}")
        else:
            st.warning("No dataset CSV files found.")
    else:
        st.warning("Dataset directory not found.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Quantum Multi-Objective Portfolio Optimization | "
    "Research Project"
)
