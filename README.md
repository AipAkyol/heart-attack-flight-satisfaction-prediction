# CMPE481 - Machine Learning Final Project

**Authors:** Alperen & Berkay

## Project Overview

This repository contains implementations of multiple machine learning models for two distinct classification tasks:
1. **Flight Satisfaction Prediction** (Balanced Dataset)
2. **Heart Attack Prediction** (Imbalanced Dataset)

The project demonstrates comprehensive machine learning pipelines including exploratory data analysis (EDA), data preprocessing, feature engineering, model training, evaluation, and comparison across different algorithms.

## Table of Contents

- [Project Structure](#project-structure)
- [Datasets](#datasets)
- [Models Implemented](#models-implemented)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Features](#features)
- [Dependencies](#dependencies)

## Project Structure

```
code/
└── CMPE481-Alperen-Berkay-Final-Code/
    ├── new_balanced_flight_satisfaction_data/
    │   ├── eda.ipynb                       # Exploratory Data Analysis
    │   ├── prep.ipynb                      # Data Preprocessing
    │   ├── models/
    │   │   ├── dnn_model.py               # Deep Neural Network
    │   │   ├── linear_svm_model.py        # Linear SVM with Calibration
    │   │   ├── random_forest_kfold.py     # Random Forest with K-Fold CV
    │   │   └── xgboost_model.py           # XGBoost Classifier
    │   ├── resources/
    │   │   ├── ohe.joblib                 # One-Hot Encoder
    │   │   ├── scaler_Age.joblib          # Age Scaler
    │   │   ├── scaler_Flight Distance.joblib
    │   │   └── scaler.joblib              # Standard Scaler
    │   └── results/
    │       ├── dnn/
    │       ├── linear_svm/
    │       ├── random_forest_kfold/
    │       └── xgboost/
    └── old_imbalanced_heart_disease_data/
        ├── eda.ipynb                       # Exploratory Data Analysis
        ├── prep.ipynb                      # Data Preprocessing with SMOTE
        ├── prep.py                         # Preprocessing Functions
        ├── train_test_split.py            # Data Splitting
        ├── models/
        │   ├── dnn_model.py
        │   ├── linear_svm_model.py
        │   ├── random_forest_kfold.py
        │   ├── random_forest.py
        │   └── xgboost_model.py
        └── results/
            ├── dnn/
            ├── linear_svm/
            ├── random_forest/
            ├── random_forest_kfold/
            └── xgboost/

presentation/                               # Project Presentation Materials
```

## Datasets

### 1. Flight Satisfaction Dataset (Balanced)
- **Task:** Binary classification of customer satisfaction
- **Target Variable:** `satisfaction` (satisfied/unsatisfied)
- **Features:** Age, Flight Distance, various service ratings, customer type, etc.
- **Preprocessing:** 
  - Standard scaling for numerical features
  - One-hot encoding for categorical variables
  - Natural class balance maintained

### 2. Heart Disease Dataset (Imbalanced)
- **Task:** Binary classification of heart attack occurrence
- **Target Variable:** `HadHeartAttack` (Yes/No → 1/0)
- **Features:** Demographics, health conditions, lifestyle factors, etc.
- **Preprocessing:**
  - Outlier removal (BMI, Sleep Hours)
  - State-level heart disease ratio mapping
  - SMOTE oversampling for class balance
  - Standard scaling and one-hot encoding

## Models Implemented

All models are implemented with comprehensive evaluation metrics and visualization:

### 1. Deep Neural Network (DNN)
- **Architecture:** 2 hidden layers (128, 64 neurons) with dropout
- **Regularization:** L2 regularization, Dropout (0.3)
- **Callbacks:** Early stopping, learning rate reduction, model checkpointing
- **Optimizer:** Adam

### 2. Linear Support Vector Machine (SVM)
- **Type:** LinearSVC with CalibratedClassifierCV
- **Kernel:** Linear (implicit)
- **Features:** Class weight balancing, probability calibration

### 3. Random Forest with K-Fold Cross-Validation
- **Estimators:** 300 trees
- **Validation:** 5-fold stratified cross-validation
- **Features:** Feature importance analysis, ensemble predictions

### 4. XGBoost Classifier
- **Type:** Gradient boosting decision tree
- **Parameters:** Tuned learning rate, max depth, min child weight
- **Features:** Built-in regularization, parallel processing

## Installation

### Prerequisites
- Python 3.8+
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd heart-attack-flight-satisfaction-prediction
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Running Individual Models

#### Flight Satisfaction Prediction

```bash
# Navigate to the project directory
cd code/CMPE481-Alperen-Berkay-Final-Code/new_balanced_flight_satisfaction_data/models

# Run Deep Neural Network
python dnn_model.py

# Run Linear SVM
python linear_svm_model.py

# Run Random Forest with K-Fold
python random_forest_kfold.py

# Run XGBoost
python xgboost_model.py
```

#### Heart Attack Prediction

```bash
# Navigate to the project directory
cd code/CMPE481-Alperen-Berkay-Final-Code/old_imbalanced_heart_disease_data/models

# Run any model (same filenames as above)
python dnn_model.py
python linear_svm_model.py
python random_forest_kfold.py
python xgboost_model.py
```

### Data Preprocessing

Explore the Jupyter notebooks for data preprocessing:
```bash
jupyter notebook code/CMPE481-Alperen-Berkay-Final-Code/new_balanced_flight_satisfaction_data/prep.ipynb
```

### Exploratory Data Analysis

```bash
jupyter notebook code/CMPE481-Alperen-Berkay-Final-Code/new_balanced_flight_satisfaction_data/eda.ipynb
```

## Results

### Flight Satisfaction Prediction (Balanced Dataset)

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------|----------|-----------|--------|----------|---------|
| **DNN** | 0.9633 | 0.9632 | 0.9519 | 0.9575 | 0.9951 |
| **Random Forest (K-Fold)** | 0.9583 | 0.9595 | 0.9449 | 0.9522 | 0.9931 |
| **Linear SVM** | 0.9362 | 0.9325 | 0.9214 | 0.9269 | 0.9788 |
| **XGBoost** | ~0.96 | ~0.96 | ~0.95 | ~0.95 | ~0.99 |

**Best Model:** Deep Neural Network (DNN) with 96.33% accuracy and 0.9951 ROC AUC

### Heart Attack Prediction (Imbalanced Dataset)

Models trained on SMOTE-balanced data and tested on real imbalanced distribution.

| Model | Strategy | Performance |
|-------|----------|-------------|
| **DNN** | SMOTE + Validation Split | High recall, handles imbalance well |
| **Random Forest** | K-Fold CV + Balanced Weights | Robust cross-validation performance |
| **Linear SVM** | Class Weights + Calibration | Good generalization |
| **XGBoost** | Scale Pos Weight | Built-in imbalance handling |

## Features

### Data Preprocessing
- ✅ Outlier detection and removal
- ✅ Missing value handling
- ✅ Feature scaling (StandardScaler, MinMaxScaler)
- ✅ One-hot encoding for categorical variables
- ✅ SMOTE for handling class imbalance
- ✅ State-level ratio mapping for geographical features

### Model Training
- ✅ Stratified K-Fold cross-validation
- ✅ Early stopping to prevent overfitting
- ✅ Learning rate scheduling
- ✅ Model checkpointing
- ✅ Hyperparameter tuning

### Evaluation Metrics
- ✅ Accuracy, Precision, Recall, F1 Score
- ✅ ROC AUC Score
- ✅ Confusion Matrix
- ✅ Classification Report
- ✅ ROC Curves

### Visualization
- ✅ Training history plots
- ✅ Confusion matrices
- ✅ ROC curves
- ✅ Feature importance (for tree-based models)
- ✅ Performance comparison plots

### Model Persistence
- ✅ Model saving (Keras, Joblib)
- ✅ Scaler and encoder persistence
- ✅ Results summary export

## Dependencies

Core libraries used in this project:
- **Python 3.8+**
- **NumPy** - Numerical computing
- **Pandas** - Data manipulation
- **Scikit-learn** - Machine learning algorithms
- **TensorFlow/Keras** - Deep learning
- **XGBoost** - Gradient boosting
- **Imbalanced-learn** - SMOTE and imbalance handling
- **Matplotlib/Seaborn** - Data visualization
- **Jupyter** - Interactive notebooks

See [requirements.txt](requirements.txt) for complete dependency list with versions.

## Model Performance Insights

### Key Findings

1. **Deep Neural Networks** perform exceptionally well on both balanced and imbalanced datasets when properly regularized
2. **Random Forest with K-Fold CV** provides reliable and consistent results with minimal overfitting
3. **XGBoost** offers excellent performance with built-in regularization
4. **Linear SVM** provides good baseline performance with fast training times
5. **SMOTE** effectively handles class imbalance in the heart disease dataset

### Best Practices Implemented

- Train-validation-test split strategy
- Stratified sampling to preserve class distribution
- Cross-validation for robust model evaluation
- Ensemble predictions from multiple folds
- Proper handling of categorical and numerical features
- Comprehensive metric tracking and visualization

## Contributing

This is an academic project for CMPE481. For questions or suggestions, please contact the authors.

## License

This project is part of academic coursework at CMPE481.

## Acknowledgments

- Dataset sources: [Add your data sources here]
- Course: CMPE481 - Machine Learning
- Institution: [Add your institution]

---

**Note:** Make sure to update file paths in the model scripts according to your data location before running the models.
