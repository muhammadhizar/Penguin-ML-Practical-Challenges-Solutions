# 🐧 Penguin ML: Practical Challenges & Solutions

A hands-on machine learning notebook that works through **13 real-world ML problems** using the Palmer Penguins dataset. Instead of just training a model and reporting accuracy, each section demonstrates a common pitfall in practical ML and how to detect or fix it.

## 📌 Overview

| Item | Details |
|------|---------|
| **Dataset** | Palmer Penguins (`seaborn.load_dataset('penguins')`) |
| **Features** | `bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g` |
| **Target** | Penguin species (Adelie, Chinstrap, Gentoo), and sex in some sections |
| **Libraries** | scikit-learn, pandas, NumPy, SciPy, Matplotlib, Seaborn |

## 🧩 Problems Covered

| # | Topic | What it demonstrates |
|---|-------|----------------------|
| 1 | **Data Leakage** | Compares results with/without a leaked feature, and wrong vs. correct scaling (scaler inside a pipeline) |
| 2 | **Missing Data** | Chi-square test on missingness; mean vs. median imputation under MCAR / MAR / MNAR scenarios |
| 3 | **Distribution Shift** | Kolmogorov–Smirnov test and accuracy drop on shifted "future" data |
| 4 | **Explainability** | Permutation importance for Random Forest, Logistic Regression, and a Decision Tree (with rules) |
| 5 | **Custom Cross-Validation** | Standard stratified CV vs. blocked (group-based) CV |
| 8 | **Anomaly Detection** | Isolation Forest, Local Outlier Factor, One-Class SVM, Mahalanobis distance |
| 10 | **Class Imbalance** | Effect of `class_weight='balanced'` on a heavily imbalanced Chinstrap problem |
| 12 | **Calibration** | Naive Bayes / Random Forest / Logistic Regression with sigmoid and isotonic calibration (Brier score) |
| 14 | **Hyperparameter Search** | Grid Search vs. Randomized Search on Gradient Boosting |
| 15 | **Noise Robustness** | Feature noise and label noise impact on accuracy |
| 16 | **Ensemble Diversity** | Eight different classifiers combined in a soft-voting ensemble |
| 17 | **Dimensionality Reduction** | PCA vs. t-SNE with silhouette scores and plots |
| 18 | **Streaming Simulation** | Static vs. incremental (SGD) vs. drift-triggered retraining models |
| 19 | **Error Analysis** | Error rates by species and body-mass group, plus a feature-engineering improvement |
| 20 | **End-to-End System** | Full pipeline (imputation, scaling, encoding), model comparison, confidence-based expert review, model saved with `joblib` |

> Problem numbers follow the original challenge list, so some numbers are skipped.

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/penguin-ml-practical-challenges.git
cd penguin-ml-practical-challenges
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
```bash
jupyter notebook penguin_ml_practical_challenges.ipynb
```

> **Note:** The notebook contains a Google Colab cell that mounts Google Drive (`from google.colab import drive`). It is only needed on Colab. If you run locally, skip or delete that cell.

## 📂 Project Structure

```
penguin-ml-practical-challenges/
├── penguin_ml_practical_challenges.ipynb   # Main notebook
├── requirements.txt                        # Python dependencies
├── .gitignore
└── README.md
```

Running the final cell also generates `penguin_model.joblib` (the trained pipeline), which is excluded from Git via `.gitignore`.

## 💡 Key Takeaways

- Always fit preprocessing **inside a pipeline** to avoid leakage.
- Test for distribution shift before trusting a model on new data.
- Accuracy alone hides problems: check calibration, class imbalance, and per-group errors.
- Route low-confidence predictions to human review in production systems.

## 👤 Author

**M. Hizar**

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
