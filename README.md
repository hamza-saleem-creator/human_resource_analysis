# HR Analytics — Employee Attrition Prediction

## Description

This project analyzes HR data to uncover the key behavioral and organizational factors driving employee turnover. Using exploratory data analysis (EDA) and supervised machine learning, it builds and compares classification models to predict which employees are likely to leave — enabling HR teams to take proactive retention action.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.9+ | Core language |
| pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| scikit-learn | Model building, evaluation, hyperparameter tuning |
| XGBoost | Gradient-boosted tree classifier |
| seaborn | Statistical data visualization |
| matplotlib | Custom plotting |
| Jupyter Notebook | Interactive analysis environment |

---

## Dataset

The dataset contains **14,999 employee records** with the following features:

| Column | Description |
|---|---|
| `satisfaction_level` | Employee self-reported satisfaction score (0.0 – 1.0) |
| `last_evaluation` | Score from the most recent performance review (0.0 – 1.0) |
| `number_project` | Number of projects the employee is currently assigned to |
| `average_monthly_hours` | Average number of hours worked per month |
| `time_spend_company` | Number of years the employee has been with the company |
| `Work_accident` | Whether the employee had a workplace accident (0 = No, 1 = Yes) |
| `left` | Target variable — whether the employee left (0 = Stayed, 1 = Left) |
| `promotion_last_5years` | Whether the employee was promoted in the last 5 years (0 = No, 1 = Yes) |
| `department` | Department name (sales, technical, support, IT, etc.) |
| `salary` | Salary band (low, medium, high) |

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/hr-attrition-prediction.git
cd hr-attrition-prediction
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place the HR dataset CSV file in the project root (or a `data/` folder if you adjust the notebook path). The notebook expects a file named `HR_comma_sep.csv` or similar — update the `pd.read_csv(...)` path in the notebook if needed.

---

## Running the Notebook

```bash
jupyter notebook "Muhammad Hamza Saleem HR Prediction-Tasks.ipynb"
```

Execute cells top-to-bottom. All EDA, preprocessing, model training, evaluation, and hyperparameter tuning steps are contained within the single notebook.

---

## Key Findings / EDA Highlights

- **Satisfaction level is the strongest predictor of attrition.** Employees who left cluster heavily at very low (< 0.2) and moderately low (0.35–0.45) satisfaction scores.
- **Overworked employees leave more.** Those averaging 250–310 monthly hours show disproportionately high attrition — suggesting burnout as a driver.
- **Project overload is a red flag.** Employees assigned 6–7 projects have significantly higher turnover rates.
- **Low-salary employees are the most at-risk group**, regardless of department.
- **Lack of promotion correlates strongly with departure.** Very few employees who left had received a promotion in the last 5 years.
- **Tenure sweet spot:** Most attrition occurs at the 3–5 year mark — employees who haven't been promoted or recognized by then tend to leave.
- **Sales and technical departments** show the highest absolute attrition counts.

---

## Model Performance Summary

Four classifiers were trained and evaluated on an 80/20 train-test split:

| Algorithm | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| **Random Forest** | **98.49%** | **97.34%** | **96.45%** | **96.89%** |
| XGBoost | 97.96% | 96.15% | 95.45% | 95.80% |
| AdaBoost | 92.80% | 86.11% | 84.08% | 85.08% |
| Logistic Regression | 86.09% | 73.12% | 68.06% | 70.50% |

**Random Forest is the best-performing model.** After hyperparameter tuning with GridSearchCV and RandomizedSearchCV, performance remained stable at ~98.5% accuracy, confirming the base model was already well-optimized for this dataset.

---

## Future Enhancements

- **Hyperparameter tuning with GridSearchCV / RandomizedSearchCV** — already prototyped in this notebook; extend to XGBoost and AdaBoost pipelines.
- **Try LightGBM** — faster training on larger datasets with comparable accuracy to XGBoost.
- **SHAP-based feature importance** — go beyond Gini impurity scores to generate locally-explainable predictions for individual employees.
- **Deploy as a Streamlit dashboard** — allow HR managers to input employee data and receive a real-time attrition risk score.
- **Class imbalance handling** — experiment with SMOTE or class-weight adjustments to further improve minority-class (attrition = 1) recall.
- **Time-series tracking** — if longitudinal data is available, model drift in satisfaction and performance scores over time.

---

## Project Structure

```
hr-attrition-prediction/
├── Muhammad Hamza Saleem HR Prediction-Tasks.ipynb   # Main analysis notebook
├── requirements.txt                                   # Python dependencies
├── .gitignore                                         # Git exclusions
└── README.md                                          # This file
```

---

## Author

**Muhammad Hamza Saleem**
