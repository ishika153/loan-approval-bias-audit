# Bias Audit of a Loan Approval Algorithm with AIF360 and SHAP

An end-to-end fairness auditing and explainability case study demonstrating how historical and proxy bias enter a loan approval classifier, how to quantify disparities using **IBM AI Fairness 360 (AIF360)**, how to mitigate bias across pre-processing and post-processing stages, and how to explain model behavior using **SHAP**.

---

## Overview

Even when protected attributes like `gender` are removed from training features ("fairness through unawareness"), machine learning models can still learn and amplify bias from historically skewed ground-truth labels and correlated proxy features (such as `industry_sector`). This notebook walks through a complete audit workflow on a synthetic loan approval dataset ($N = 10,000$).

### Key Objectives
1. **Generate Synthetic Biased Lending Data:** Simulate creditworthiness signals alongside historical label penalties against the unprivileged group (`gender = 0`) and a correlated proxy variable (`industry_sector`).
2. **Baseline Fairness Audit:** Measure ground-truth label bias and baseline Logistic Regression disparities using standard fairness metrics.
3. **Pre-Processing Mitigation (`Reweighing`):** Adjust training sample weights to improve demographic parity before training.
4. **Post-Processing Mitigation (`EqOddsPostprocessing`):** Adjust decision thresholds across groups to improve equalized odds after training, illustrating the inherent trade-off between demographic parity and equalized odds.
5. **Model Explainability (`SHAP`):** Audit global feature importance, individual loan denials, and matched-pair counterfactuals isolating proxy-feature impact.

---

## Tech Stack & Dependencies

* **Python 3** (tested in Google Colab)
* **`aif360`** — Dataset wrappers (`BinaryLabelDataset`), fairness metrics (`BinaryLabelDatasetMetric`, `ClassificationMetric`), and mitigation algorithms (`Reweighing`, `EqOddsPostprocessing`)
* **`shap`** — `LinearExplainer` for global, local, and counterfactual feature attributions
* **`scikit-learn`** — `LogisticRegression`, `StandardScaler`, `train_test_split`
* **`pandas` & `numpy`** — Data generation and manipulation

---

## Setup & Installation

Run the notebook sequentially in Google Colab or a local Jupyter environment:

```bash
pip install aif360 shap scikit-learn pandas --quiet
