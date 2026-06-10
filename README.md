# Fraud Detection Using Machine Learning

## Overview

This project develops a Machine Learning-based Fraud Detection System using the **AIML Dataset.csv** transaction dataset. The objective is to identify fraudulent financial transactions by analyzing transaction patterns, customer behavior, transaction amounts, account balances, and transaction types.

The project compares multiple machine learning algorithms and selects the best-performing model based on fraud detection performance in a highly imbalanced dataset.

---

## Dataset

**Dataset Name:** AIML Dataset.csv

### Dataset Features

| Feature        | Description                                          |
| -------------- | ---------------------------------------------------- |
| step           | Time step of transaction                             |
| type           | Transaction type (PAYMENT, TRANSFER, CASH_OUT, etc.) |
| amount         | Transaction amount                                   |
| nameOrig       | Sender account ID                                    |
| oldbalanceOrg  | Sender balance before transaction                    |
| newbalanceOrig | Sender balance after transaction                     |
| nameDest       | Receiver account ID                                  |
| oldbalanceDest | Receiver balance before transaction                  |
| newbalanceDest | Receiver balance after transaction                   |
| isFraud        | Fraud label (1 = Fraud, 0 = Legitimate)              |
| isFlaggedFraud | Existing rule-based fraud flag                       |

### Dataset Statistics

* Total Transactions: **3,317,558**
* Fraudulent Transactions: **2,853**
* Fraud Rate: **0.086%**
* Highly Imbalanced Dataset

---

## Project Workflow

### 1. Data Loading and Exploration

* Loaded transaction dataset using Pandas.
* Checked:

  * Missing values
  * Data types
  * Fraud distribution
  * Fraud ratio

### 2. Exploratory Data Analysis (EDA)

Performed several analyses:

#### Fraud Rate by Transaction Amount

* Transactions divided into quantile-based amount buckets.
* Higher transaction amounts showed significantly higher fraud risk.

#### Transaction Type Analysis

* Fraud rate analyzed across:

  * PAYMENT
  * TRANSFER
  * CASH_OUT
  * DEBIT

#### Time-Based Analysis

* Extracted hour from transaction step.
* Analyzed:

  * Hourly fraud rate
  * Transaction volume
  * Day vs Night fraud patterns

#### Correlation Analysis

Generated correlation heatmap to identify multicollinearity among balance-related features.

---

## Feature Engineering

### Log Transformation

Applied logarithmic transformation:

```python
log_amount = np.log1p(amount)
```

Purpose:

* Reduce skewness
* Improve model learning

### High Amount Flag

Created:

```python
is_high_amount
```

Flags transactions above the 99th percentile.

### Balance Difference Features

Created:

```python
balance_diff_orig
balance_diff_dest
```

These capture money movement patterns more effectively than raw balances.

### Feature Reduction

Dropped highly correlated features:

* oldbalanceOrg
* newbalanceOrig
* oldbalanceDest
* newbalanceDest

### Label Encoding

Encoded transaction type into numerical format.

---

## Data Preprocessing

### Missing Value Handling

Numerical columns filled with zero where necessary.

### Feature Scaling

Used:

```python
RobustScaler
```

Benefits:

* Resistant to outliers
* Better scaling for financial transaction data

### Train-Test Split

```python
80% Training
20% Testing
```

Using stratified sampling to preserve fraud distribution.

---

## Machine Learning Models

### Logistic Regression

Parameters:

```python
class_weight='balanced'
max_iter=300
```

### Random Forest

Parameters:

```python
n_estimators=50
max_depth=12
class_weight='balanced'
```

### XGBoost

Parameters:

```python
n_estimators=100
max_depth=6
learning_rate=0.1
tree_method='hist'
scale_pos_weight=imbalance_ratio
```

---

## Model Evaluation Metrics

Due to severe class imbalance, the following metrics were used:

* Precision
* Recall
* F1 Score
* ROC-AUC
* PR-AUC (Primary Metric)

### Initial Results

| Model               | ROC-AUC | PR-AUC |
| ------------------- | ------- | ------ |
| Logistic Regression | 0.9681  | 0.4044 |
| Random Forest       | 0.9947  | 0.7707 |
| XGBoost             | 0.9959  | 0.8213 |

### Best Model

**XGBoost**

Reason:

* Highest ROC-AUC
* Highest PR-AUC
* Better fraud detection capability

---

## Threshold Optimization

Precision-Recall analysis was performed to select an operating threshold.

Optimal Threshold:

```python
0.6456
```

Performance:

* Recall ≈ 90%
* Improved precision
* Reduced false positives

---

## Fine-Tuning

### Tuned XGBoost

```python
n_estimators=200
max_depth=4
learning_rate=0.05
min_child_weight=50
```

### Tuned Random Forest

```python
n_estimators=100
max_depth=10
min_samples_leaf=100
```

### Tuned Logistic Regression

```python
C=0.3
```

---

## Final Model Performance

### Tuned XGBoost

| Metric  | Value  |
| ------- | ------ |
| ROC-AUC | 0.9960 |
| PR-AUC  | 0.7971 |

Confusion Matrix Results:

| Metric          | Count   |
| --------------- | ------- |
| True Positives  | 527     |
| False Negatives | 44      |
| False Positives | 10,083  |
| True Negatives  | 652,858 |

### Fraud Detection Capability

* Recall: 92.3%
* Precision: 5.0%

The model successfully identifies most fraudulent transactions while maintaining acceptable operational costs.

---

## Model Saving

The best model is saved using Joblib:

```python
joblib.dump(best_model_artifact,
            "best_fraud_model_tuned.pkl")
```

Saved Components:

* Trained model
* Decision threshold
* Feature list
* Model name

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* XGBoost
* Joblib
* Google Colab

---

## Project Structure

```text
Fraud-Detection-ML/
│
├── AIML Dataset.csv
├── Fraud_Detection.ipynb
├── best_fraud_model_tuned.pkl
├── README.md
│
└── outputs/
    ├── confusion_matrix.png
    ├── fraud_rate_by_type.png
    ├── fraud_rate_by_hour.png
    └── model_comparison.png
```

---

## Conclusion

This project demonstrates the effectiveness of Machine Learning for financial fraud detection on highly imbalanced transaction data. Through feature engineering, class imbalance handling, threshold optimization, and model tuning, XGBoost achieved superior performance and was selected as the final deployment model.

The system can assist financial institutions in detecting suspicious transactions, reducing fraud losses, and improving customer trust.
