# Wine Type & Quality Prediction Using Machine Learning

End-to-end Machine Learning project for Exploratory Data Analysis (EDA), **Wine Type classification** (`Red` vs. `White`), and **Wine Quality prediction** (`Low`, `Medium`, `High`) using physicochemical properties.

## Project Objectives
1. Perform comprehensive Exploratory Data Analysis (EDA) and 2D PCA visualization on the combined red and white wine dataset (`winequalityN.csv`).
2. Build leak-free Scikit-Learn `Pipeline` workflows with `StandardScaler` inside 5-Fold Stratified Cross-Validation.
3. Train and benchmark **6 supervised Machine Learning algorithms**:
   - Logistic Regression
   - K-Nearest Neighbors (KNN)
   - Support Vector Machine (SVM with RBF kernel)
   - Decision Tree
   - Random Forest
   - XGBoost
4. Select the best-performing model for both targets using Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrices, and Feature Importance.

## Dataset
- **Source:** Combined Red & White Wine Quality Dataset (`winequalityN.csv`)
- **Features:** 11 physicochemical attributes (fixed/volatile acidity, citric acid, residual sugar, chlorides, free/total sulfur dioxide, density, pH, sulphates, alcohol).
- **Targets:**
  - **Task A (`type`):** Binary classification (`red` vs. `white`).
  - **Task B (`quality`):** Multi-class classification grouped into `Low` (<= 5), `Medium` (= 6), and `High` (>= 7).

---

## Model Benchmark Results

### Task A: Wine Type Classification (`Red` vs. `White`)
| Model | CV Accuracy (%) | Test Accuracy (%) | Precision (%) | Recall (%) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **99.52** | **99.92** | **100.00** | **99.90** | **0.9995** | **0.9999** |
| SVM (RBF) | 99.50 | 99.77 | 99.79 | 99.90 | 0.9985 | 0.9998 |
| Random Forest | 99.44 | 99.77 | 99.79 | 99.90 | 0.9985 | 1.0000 |
| Logistic Regression | 99.38 | 99.46 | 99.69 | 99.59 | 0.9964 | 0.9990 |
| KNN | 99.21 | 99.46 | 99.69 | 99.59 | 0.9964 | 0.9998 |
| Decision Tree | 98.78 | 99.07 | 99.49 | 99.28 | 0.9938 | 0.9858 |

**Key Takeaway (Task A):** **XGBoost** achieved the highest overall score (**99.92% Test Accuracy**, **100.00% Precision**, **0.9995 F1-Score**), demonstrating that physicochemical properties cleanly separate red and white wines.

---

### Task B: Wine Quality Classification (`Low` / `Medium` / `High`)
| Model | CV Accuracy (%) | Test Accuracy (%) | Precision (Macro %) | Recall (Macro %) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **70.39** | **73.63** | **74.94** | **72.14** | **0.7328** |
| XGBoost | 69.21 | 70.53 | 71.14 | 69.22 | 0.7004 |
| KNN | 59.25 | 62.10 | 61.97 | 61.19 | 0.6155 |
| Decision Tree | 59.98 | 61.56 | 61.33 | 59.41 | 0.6018 |
| SVM (RBF) | 61.86 | 62.26 | 64.12 | 57.90 | 0.5946 |
| Logistic Regression | 57.27 | 59.47 | 60.49 | 54.90 | 0.5620 |

**Key Takeaway (Task B):** **Random Forest** outperformed every other classifier (**73.63% Test Accuracy**, **70.39% 5-Fold CV Accuracy**, **0.7328 Macro F1-Score**), followed by **XGBoost** (**70.53%** accuracy). Tree-based ensembles handle overlapping sensory quality ratings near the middle score (`6`) much better than linear and distance-based baselines.

---

## Repository Structure
- `wine_quality_prediction.ipynb` — Complete Jupyter/Kaggle notebook (EDA, PCA, Task A & Task B benchmarks, ROC curves, confusion matrices, and feature importance).
- `README.md` — Project overview and benchmark summary.

## How to Run Locally
```bash
git clone [https://github.com/Abdul-code65/wine-quality-prediction-ml.git](https://github.com/Abdul-code65/wine-quality-prediction-ml.git)
cd wine-quality-prediction-ml
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
jupyter notebook wine_quality_prediction.ipynb
