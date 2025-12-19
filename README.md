# 🛡️ GuardianAI: Graph-Based Financial Crime Detection

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)
![NetworkX](https://img.shields.io/badge/Graph-PageRank-green)

**GuardianAI** is a machine learning system designed to detect money laundering rings in financial transaction networks. Unlike traditional fraud models that look at transactions in isolation, GuardianAI utilizes **Graph Theory (PageRank)** to identify "mule accounts" based on their network centrality.

---

## 🚩 The Problem
Money laundering often involves "Smurfing"—breaking large sums into small, seemingly innocent transfers. Standard rule-based engines miss these patterns because they lack context.
* **Challenge:** Detect fraud in a highly imbalanced dataset (0.1% fraud rate).
* **Solution:** Feature Engineering using Network Topology + Gradient Boosting.

## ⚙️ Technical Architecture
1.  **Graph Construction:** Converted 6 million transaction logs (PaySim dataset) into a Directed Graph using `NetworkX`.
2.  **Feature Engineering:** Calculated **PageRank** scores for every user to measure their influence/centrality in the flow of funds.
3.  **Modeling:** Trained an **XGBoost Classifier** on hybrid features (Transactional + Graph).
4.  **Deployment:** Built an interactive **Streamlit Dashboard** for analysts to simulate and flag high-risk transactions.

## 📊 Results
The addition of Graph Features (PageRank) significantly improved detection capabilities:
* **AUPRC (Precision-Recall Area):** 0.9583
* **Recall:** 100% (Caught all fraud cases in the test set)
* **Key Insight:** High `Receiver PageRank` was a top predictor of fraud, validating the "Mule Account" hypothesis.

## 🚀 How to Run Locally

### 1. Clone the Repository
```bash
git clone [https://github.com/YOUR_USERNAME/graph-fraud-detection.git](https://github.com/YOUR_USERNAME/graph-fraud-detection.git)
cd graph-fraud-detection