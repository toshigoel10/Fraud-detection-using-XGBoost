# Credit Card Fraud Detection using XGBoost

## Project Overview

This project focuses on identifying fraudulent credit card transactions using Machine Learning. It uses the XGBoost classification algorithm to distinguish between legitimate and fraudulent transactions.

A major challenge addressed in this project is class imbalance, where fraudulent transactions represent only a very small proportion of the dataset. SMOTE is used to address this imbalance, followed by model evaluation and classification threshold analysis.

## Objectives

- Build a machine learning model for credit card fraud detection.
- Analyze and preprocess transaction data.
- Handle class imbalance using SMOTE.
- Train an XGBoost classification model.
- Evaluate performance using multiple classification metrics.
- Explore classification threshold optimization.
- Analyze feature importance to understand model predictions.

## Dataset

The project uses a credit card transaction dataset containing:

- **Total Transactions:** 284,807
- **Input Features:** 30
- **Legitimate Transactions:** 284,315
- **Fraudulent Transactions:** 492
- **Target Column:** `Class`

Target labels:
- `0` – Legitimate transaction
- `1` – Fraudulent transaction

The dataset is highly imbalanced, with fraudulent transactions accounting for approximately 0.17% of all transactions.

## Technologies Used

- **Language:** Python
- **Libraries:** Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning:** XGBoost, Scikit-learn
- **Imbalanced Learning:** Imbalanced-learn (SMOTE)
- **Environment:** Google Colab / Jupyter Notebook

## Machine Learning Workflow

### 1. Data Loading and Exploration
- Loaded the credit card transaction dataset.
- Inspected dataset dimensions, feature distributions and class distribution.
- Identified the severe imbalance between legitimate and fraudulent transactions.

### 2. Data Preprocessing
- Separated input features and target labels.
- Applied StandardScaler to the `Time` and `Amount` features.
- Split the dataset into training and testing sets using an 80:20 ratio with stratification.

### 3. Handling Class Imbalance using SMOTE
Applied Synthetic Minority Over-sampling Technique (SMOTE) to the training data.

Class distribution before SMOTE:
- Legitimate: 227,451
- Fraudulent: 394

Class distribution after SMOTE:
- Legitimate: 227,451
- Fraudulent: 113,725

### 4. Model Training using XGBoost

Implemented an XGBoost classifier with the following configuration:

- Number of estimators: 300
- Maximum depth: 6
- Learning rate: 0.1
- Subsample: 0.8
- Column sampling: 0.8
- Objective: Binary Logistic Classification

The model was trained on the SMOTE-resampled training dataset.

### 5. Model Evaluation

Evaluated the model using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC Score

Initial evaluation at the default classification threshold of 0.5:

| Metric | Score |
|---|---:|
| Accuracy | 99.94% |
| Precision | 78.70% |
| Recall | 86.73% |
| F1-Score | 82.52% |
| ROC-AUC | 97.81% |

### 6. Classification Threshold Analysis

Experimented with different classification thresholds between 0.1 and 0.9 to study their impact on fraud detection.

The notebook identified 0.9 as the threshold producing the highest F1-score in this experiment.

| Metric | Result |
|---|---:|
| Selected Threshold | 0.9 |
| F1-Score | 86.63% |
| Fraud Precision | 0.91 |
| Fraud Recall | 0.83 |
| Fraud F1-Score | 0.87 |

This experiment demonstrates how adjusting the classification threshold can influence the balance between precision and recall.

### 7. Feature Importance

Analyzed XGBoost feature importance to identify influential features.

Some of the top features identified were:
- V14
- V10
- V4
- V12
- V8
- V13
- Amount

## Key Learning Outcomes

- Understanding classification problems with highly imbalanced datasets.
- Applying SMOTE for minority-class oversampling.
- Building and training an XGBoost classifier.
- Evaluating models beyond accuracy using precision, recall and F1-score.
- Understanding ROC-AUC and classification thresholds.
- Interpreting model feature importance.
- Exploring the trade-off between false positives and false negatives.

## Project Structure

```text
Fraud-detection-using-XGBoost/
│
├── CS2.ipynb
└── README.md
```

## How to Run

1. Clone the repository:

   ```bash
   git clone https://github.com/toshigoel10/Fraud-detection-using-XGBoost.git
   ```

2. Install the required libraries:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn
   ```

3. Open `CS2.ipynb` in Google Colab or Jupyter Notebook.

4. Download the credit card dataset separately and provide it when prompted by the notebook's upload cell.

5. Run the notebook cells sequentially.

## Limitations and Future Improvements

- Fit preprocessing transformations only on training data to avoid data leakage.
- Select the classification threshold using validation data rather than the final test set.
- Explore hyperparameter tuning to improve model performance.
- Experiment with additional classification algorithms.
- Perform detailed false-positive and false-negative analysis.
- Evaluate the model on unseen data to assess generalization.

---

**Project Type:** Machine Learning | Binary Classification | Fraud Detection
