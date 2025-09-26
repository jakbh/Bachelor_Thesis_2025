# The $\Gamma$ approach for the robust shortest path problem (BachelorThesis_2025 by Julian Vignisson)

This repo studies robust shortest paths on a directed bus network of Chicago. It compares two methods to comparte robust shortest paths:
- A graph-based N+1 evaluation (Bertsimas–Sim) using A* or Dijkstra
- A MILP formulation solved using IBM CPLEX (docplex)


## Setup (Windows, PowerShell)

- Create and activate a Python 3.10 environment (3.9-3.12 should also work, 3.13 doesn't)
- Install IBM ILOG CPLEX Optimization Studio, the community edition is to small to solve the problem. However, a suffice CPLEX Optmization Studio can be accessed through "https://community.ibm.com/community/user/blogs/xavier-nodet1/2020/07/09/cplex-free-for-students".
- Access through DOcplex (pip install docplex)
- If CPLEX isn’t available(skip CPLEX flag in pipeline.py), some scripts can still run with N+1 and nominal paths

## Scripts and workflows

- pipeline.py
	- Loads data, derives scenario’s time-group mask, computes c_e and d_e from the subset (k-NN or time-group), and solves:
		- Graph path: nominal, or robust via N+1
		- CPLEX robust MILP (if available)
	- Returns per-method path and times; includes evaluation helpers (edge Jaccard, cost on scenario/knn mean)
	Arguments:
	--graph_costs robust  (activates N+1 algorithm)
	Can be excuted as n+1: python pipeline.py --data_all Data/data-all.csv --graph_all Data/graph.csv --scenario 10 --graph_costs robust
	or compare cplex with nominal: python pipeline.py --data_all Data/data-all.csv --graph_all Data/graph.csv --scenario 10 --graph_costs nominal --plot show

-validate_robust_equivalence.py
	- Compares the two robust solutions for a secenario with random gamma => shows equivalance.
	python validate_robust_equivalence.py --num-runs 100 --k 50 --gamma-min 1 --gamma-max 50 --verbose

- visual/robust_paths/batch_robust_paths.py
	- Time-group mode (`--use-time-groups`) in batch_robust_paths ignores k-NN and uses only time-based matching in the group.
	- Combined CSVs use record_type in {top5, eval};
	- Train robust paths via CPLEX on a train split; select top-5 most frequent robust paths; evaluate them on test scenarios.
	- Supports time-group sweeps (`--use-time-groups` and `--time-groups all`), Γ sweeps (`--gammas`), and per-scenario timing logs.
	- Train/test sizes accept counts or percentages (e.g., `--train-size 66%`).
	- Outputs combined CSV per run under `visual/`, starting with top-5 rows then evaluation rows.
	Example from root directory (single Gamma):
	python .\visual\robust_paths\batch_robust_paths.py --gamma 5 --train-size 66% --method astar --use-time-groups
	Example (k sweep):
	python .\visual\robust_paths\batch_robust_paths.py --gamma 20 --k 10 --train-size 200 --method dijkstra

- visual/runtime/benchmark_runtime.py
	- compares runtimes of n+1 algorithm and MILP model
	python .\visual\runtime\benchmark_runtime.py

- Methods for ploting:
	- visual/ce_de_legacy/ce_de_plots.py , plots for uncertainty interval visual
	- gamma_sweep.py , gamma comparison on same scenario with robust surcharge
	- gamma_ratio_boxplot.py , k_ratio_boxplot.py, timegroup_ratio_boxplot.py , boxplots of the results from batch_robust_paths
	- plot_network.py graph with missing edges

## Core modules

- features.py
	- speeds_to_times: mph to minutes using haversine edge lengths
	- compute_c_d: per-edge mean c_e and (max−mean) d_e
	- k_nearest_indices: k-NN over time vectors, with optional mask

- graph_helpers.py
	- build_graph_with_weights: per-scenario time series on edges
	- build_graph_template: reusable graph for vectorized N+1 with edge indices

- solver.py
	- solve_graph: A* or Dijkstra with vectorized weight support and heuristic caching
	- solve_cplex_robust: Bertsimas–Sim robust shortest path via docplex/cplex
	- solve_nplus1_graph: N+1 evaluation over candidate π on a reusable graph

- pipeline_utils.py
	- path_edges_from_nodes, path_cost_minutes, edge_jaccard
	- parse/split helpers for train/test over a provided pool

- visualize.py
	- visualize_paths, render_run_plot

