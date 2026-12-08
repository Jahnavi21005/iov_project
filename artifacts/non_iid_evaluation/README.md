# Experiment 2: Non-IID Federated Learning Evaluation

**Experiment ID:** EXP-02-NON-IID-FEDERATED-EVALUATION  
**Project:** Privacy-Preserving Misbehavior Detection in IoV Using Federated Learning and Blockchain  

## 1. Overview & Research Objective
This experiment investigates the effect of non-IID (heterogeneous) vehicular client data distributions on Federated Learning (FedAvg) performance. Client heterogeneity is generated using a **Dirichlet label-distribution partitioning strategy** across three concentration levels:
- **$\alpha = 0.1$:** Strongly heterogeneous label skew (clients experience extreme attack concentration or zero attack traffic).
- **$\alpha = 0.5$:** Moderately heterogeneous label skew.
- **$\alpha = 1.0$:** Mildly heterogeneous label skew.

## 2. Experimental Hygiene & Leakage Prevention
1. **Zero Data Contamination:** Only the designated training partition ($N = 490,154$) is used to build client partitions.
2. **Untouched Test Partitions:** All models are evaluated against the unchanged **Chronological Stream Test Set** ($N = 122,542$) and the **Zero-Overlap Novel Test Set** ($N = 23,298$) established in Experiment 1.
3. **Strict Partition Disjointness:** Every training sample is allocated to exactly one client (zero overlap, union matches training set).
4. **Missing-Class Handling:** Safe local SGD `partial_fit` using explicit `classes=[0, 1]`.

## 3. How to Reproduce
Execute the experiment script directly from the project root:

```powershell
python src/non_iid_eval.py
```

To run the automated validation test suite:

```powershell
python -m pytest tests/test_non_iid_eval.py -v
```

## 4. Key Artifacts
- `partition_metadata.json`: Exact sample counts, class distributions, and Dirichlet proportions.
- `training_config.json`: Model hyperparameters, optimizer settings, and random seed.
- `non_iid_metrics.json`: Detailed evaluation metrics for all alpha levels.
- `consolidated_report.json`: Executive summary, comparison tables, and research insights.
- `client_distribution_summary.csv`: Tabular client sample and class counts.
- `per_round_training_logs.json`: Per-round parameter norms and convergence history.
- `client_class_distribution_plot.png`: Visualization of label skew across alpha levels.
- `model_performance_comparison_plot.png`: Comparative bar chart of detection performance.
