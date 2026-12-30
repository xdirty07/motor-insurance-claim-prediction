# Motor Insurance Claim Prediction

A Machine Learning project that predicts the likelihood of a motor insurance policyholder filing an insurance claim.

## Project Overview

This project focuses on building and evaluating machine learning models for motor insurance claim prediction. It includes data understanding, preprocessing, model training, evaluation, and deployment through a Streamlit web application.

## Dataset Information

- **Dataset:** French Motor Third-Party Liability (freMTPL2freq)
- **Source:** OpenML
- **OpenML Dataset ID:** 41214
- **Records:** 678,013
- **Original Features:** 12
- **Target Variable:** `HasClaim`

The target variable is derived from `ClaimNb`:

- `1` — At least one claim
- `0` — No claim

**Note:** This project uses a French motor insurance dataset, not an Indian insurance dataset.

## Project Workflow

1. Data Understanding and Exploration
2. Data Preprocessing
3. Feature Encoding and Scaling
4. Train-Test Split
5. Model Training
6. Model Evaluation
7. Streamlit Deployment

## Model Performance

The Decision Tree model achieved the best overall F1-score and ROC-AUC among the evaluated models.

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 64.78% |
| Precision |  8.42% |
| Recall    | 60.85% |
| F1-Score  | 14.79% |
| ROC-AUC   | 0.6871 |
| PR-AUC    | 0.1201 |

The dataset is highly imbalanced, with approximately 5% positive claim records. Therefore, accuracy alone is not sufficient to evaluate model performance.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Jupyter Notebook
- Git and GitHub

## Project Structure

```text
motor-insurance-claim-prediction/
│
├── app.py
├── requirements.txt
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 01_data_understanding.py
│   ├── 02_data_preprocessing.ipynb
│   ├── 02_data_preprocessing.py
│   ├── 03_model_training.ipynb
│   ├── 03_model_training.py
│   ├── 04_model_depyloyment.ipynb
│   └── 04_model_depyloyment.py
│
└── data/
    └── processed/
        ├── decision_tree_model.pkl
        ├── encoder.pkl
        └── scaler.pkl
```

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/xdirty07/motor-insurance-claim-prediction.git
cd motor-insurance-claim-prediction
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Live Demo

[Open Motor Insurance Claim Prediction App](https://motor-insurance-claim-prediction.streamlit.app/)

## Limitations

- The dataset represents French motor insurance policies and may not generalize to other markets.
- The dataset has significant class imbalance.
- Predicted probabilities should not be interpreted as calibrated real-world claim probabilities.
- Model performance may vary on unseen datasets.

## Author

**Amit Singh**

GitHub: [@xdirty07](https://github.com/xdirty07)
