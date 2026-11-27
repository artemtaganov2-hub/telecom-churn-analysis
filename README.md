# Telecom Customer Churn Analysis & Prediction

## Project Overview
This project explores customer behavior in a telecommunications company (a domain directly relevant to **Orange**) to identify the key drivers of customer churn and build machine learning models capable of predicting at-risk subscribers. 

The dataset (`telecom_users.csv`, ~5,986 records after cleaning) was loaded into a relational **SQLite** database, queried using SQL (with CTEs), analyzed through Exploratory Data Analysis (EDA), and used to train multiple classification models including a custom Stacking ensemble.

---

## Tech Stack
* **Database & Querying:** SQLite (`sqlite3`), SQL (CTE, filtering)
* **Data Manipulation:** Python, `pandas`, `numpy`
* **Data Visualization:** `matplotlib`, `seaborn`
* **Statistics & ML:** `scipy` (Pearson correlation), `scikit-learn` (Logistic Regression, Random Forest, Gradient Boosting, Decision Tree, KNN, Stacking, `GridSearchCV`, `StratifiedKFold`), `xgboost`

---

## Key Business Insights (EDA)
* **Overall Churn Rate:** **26.5%** of the customer base churned, indicating a significant retention challenge and class imbalance.
* **Critical Retention Window:** Churn is heavily concentrated in the **first 1–3 months** of service (`tenure = 1` has the highest churn probability), dropping below 5% for loyal customers (65+ months).
* **Contract Type is the #1 Retention Driver:** Month-to-month subscribers have a **~43% churn rate**, compared to **~12%** for 1-year contracts and **~3%** for 2-year contracts.
* **Payment Method & Billing Impact:** Customers paying manually via **Electronic check** have a **~45% churn rate** (and over **50%** when combined with a month-to-month contract), whereas automatic payments (Credit Card / Bank Transfer) keep churn around **15–17%**.
* **Service Ecosystem & Pricing:** 
  * **Fiber optic** users pay the highest average monthly bill (**~$92**) and show an alarmingly high churn rate (**~42%**), compared to DSL (**~19%**) and no-internet users (**~8%**).
  * Subscribing to value-added support services (`OnlineSecurity`, `TechSupport`, `DeviceProtection`) cuts churn nearly in half (**14–22%** vs. **29–31%** for non-users).
  * A strong positive correlation (**r = 0.954**) exists between customer tenure and the number of connected services.

---

## Business Recommendations
1. **Onboarding Focus (Months 1–3):** Launch targeted retention campaigns and check-in offers during the first 90 days to get new subscribers past the initial drop-off cliff.
2. **Incentivize Long-Term Contracts & Auto-Pay:** Offer discounts or bonus services to migrate `Month-to-month` + `Electronic check` users to annual contracts and automatic card/bank payments.
3. **Bundle Support Services with Fiber Optic:** Include free trial periods of `TechSupport` or `OnlineSecurity` for high-paying Fiber optic customers to reduce their high churn rate.

---

## Machine Learning Pipeline
1. **Preprocessing:** Cleaned missing values via SQL, encoded categorical variables, applied log transformation to skewed `tenure`, and removed non-informative features (`customerID`, `gender`, `PhoneService`).
2. **Hyperparameter Tuning:** Used `GridSearchCV` with 5-fold `StratifiedKFold` cross-validation optimizing for **ROC-AUC**.
3. **Models Evaluated:** Gradient Boosting, Random Forest, Logistic Regression, Decision Tree, K-Nearest Neighbors, and a **Stacking Classifier** (using Logistic Regression as the meta-learner).

---

## Repository Structure
* `churn_analysis.ipynb` — Full Jupyter Notebook containing SQL queries, EDA visualizations, statistical tests, and ML modeling. *(Update filename if needed)*
* `telecom_users.csv` — Source dataset.

👉 **[Click here to view the full code, charts, and model evaluation in the Jupyter Notebook](./churn_analysis.ipynb)**
