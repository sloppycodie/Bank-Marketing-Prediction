# Bank Marketing Subscription Prediction

## Project Overview

This project focuses on predicting whether a customer will subscribe to a bank term deposit based on their demographic information, financial situation, and previous marketing campaign interactions.

The goal is to build a machine learning classification model that can help banks identify potential customers and make their marketing campaigns more efficient.

I used **XGBoost Classifier** and explored preprocessing, class imbalance handling, hyperparameter tuning, and classification threshold selection.

## Dataset

The dataset contains customer information and details about previous marketing campaigns.

**Target variable:** `y`

- `0` – Customer did not subscribe.
- `1` – Customer subscribed.

The target classes are imbalanced, with significantly fewer customers subscribing to the term deposit.

> Dataset source: [Add your dataset source link here]

## Project Structure

```text
Bank-Marketing-Classification/
│
├── notebooks/
│   ├── EDA.ipynb
│   └── preprocessing_training.ipynb
│
├── models/
│   └── bank_marketing_xgb.pkl
│
├── README.md
└── requirements.txt
```

## Workflow

### 1. Exploratory Data Analysis (EDA)

- Examined dataset structure and data types.
- Analyzed missing and unknown categorical values.
- Investigated target class imbalance.
- Explored numerical distributions and outliers.
- Examined relationships between features and the target variable.

### 2. Data Preprocessing

- Removed irrelevant columns such as `employee_id` is not applicable here; the dataset's irrelevant columns were reviewed during preprocessing.
- Excluded `duration` because call duration is only known after the customer interaction and would cause target leakage for a pre-contact prediction task.
- Used `SimpleImputer` to handle missing values.
- Applied One-Hot Encoding to categorical features.
- Used a `ColumnTransformer` to apply different preprocessing steps to numerical and categorical features.
- Integrated preprocessing and model training using a Scikit-learn Pipeline.

### 3. Model Training

Used **XGBoost Classifier** for binary classification.

To address class imbalance, I used `scale_pos_weight` to give more importance to the minority class.

### 4. Hyperparameter Tuning

Used `RandomizedSearchCV` with `StratifiedKFold` cross-validation.

The tuning process optimized **Average Precision (PR-AUC)** because identifying the minority class was an important objective.

Best cross-validation Average Precision:

**0.3772**

### 5. Threshold Selection

The default classification threshold of 0.5 was not ideal for identifying subscribing customers.

I explored a lower threshold and selected **0.3** as the final operating threshold to improve positive-class detection.

## Model Performance

The tuned XGBoost model was evaluated on the test set using a threshold of 0.3.

| Metric              |  Score |
| ------------------- | -----: |
| Accuracy            |   0.88 |
| Precision (Class 1) |   0.45 |
| Recall (Class 1)    |   0.29 |
| F1-score (Class 1)  |   0.35 |
| ROC-AUC             | 0.7709 |
| PR-AUC              | 0.3634 |

### Confusion Matrix

```text
[[765  36]
 [ 74  30]]
```

- True Negatives: 765
- False Positives: 36
- False Negatives: 74
- True Positives: 30

The model correctly identified 30 out of 104 customers who subscribed.

Although the model achieved reasonable overall accuracy, identifying the minority class remains challenging.

## Feature Importance

The most important features according to the trained XGBoost model were:

| Feature           | Importance |
| ----------------- | ---------: |
| poutcome_success  |     0.2598 |
| month_oct         |     0.0763 |
| contact_unknown   |     0.0720 |
| housing_yes       |     0.0697 |
| month_jun         |     0.0546 |
| loan_yes          |     0.0358 |
| month_mar         |     0.0329 |
| month_feb         |     0.0329 |
| marital_married   |     0.0254 |
| contact_telephone |     0.0249 |

The previous campaign outcome (`poutcome_success`) was the most important feature.

Feature importance represents the model's use of features and does not establish causation.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SciPy
- Joblib
- Jupyter Notebook

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/sloppycodie/Bank-Marketing-Prediction.git
cd Bank-Marketing-Classification
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Open the notebooks:

```bash
jupyter notebook
```

4. Run `EDA.ipynb` to explore the dataset.

5. Run `preprocessing_training.ipynb` to preprocess the data, train the model, and evaluate its performance.

## Model Limitations

- The dataset has an imbalanced target distribution.
- Minority-class recall remains relatively low.
- The selected classification threshold represents a trade-off between precision and recall.
- Test-set results should be interpreted cautiously because the test set was used during experimentation and threshold exploration.
- Feature importance does not explain causal relationships.

## Future Improvements

- Improve minority-class detection.
- Explore additional classification algorithms.
- Perform more robust model validation.
- Evaluate model performance using different business cost assumptions.

## Author

Created as a hands-on machine learning classification project to practice the end-to-end machine learning workflow, from exploratory data analysis to model evaluation.
