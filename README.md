# Cardiovascular Disease Prediction

A machine learning project that predicts the presence of cardiovascular disease using logistic regression, implemented both from scratch and with scikit-learn.

## Overview

This project implements binary classification to predict cardiovascular disease presence based on patient demographic data, clinical measurements, and lifestyle factors.

## Dataset

The dataset is obtained from Kaggle and contains 70,000 patient records with the following features:

### Features Used

- **age**: Age in days
- **weight**: Weight in kilograms
- **ap_hi**: Systolic blood pressure (mmHg)
- **ap_lo**: Diastolic blood pressure (mmHg)
- **cholesterol**: Cholesterol level (1: Normal, 2: Above normal, 3: Well above normal)
- **gluc**: Glucose level (1: Normal, 2: Above normal, 3: Well above normal)
- **active**: Physical activity (0: No, 1: Yes)

### Target Variable

- **cardio**: Presence of cardiovascular disease (0: Absent, 1: Present)

## Implementation

The project includes two implementations:

### 1. From Scratch Implementation
- Logistic regression with gradient descent
- Custom cost function (binary cross-entropy)
- Feature scaling using standardization
- L2 regularization support
- Achieved accuracy: ~65-72%

### 2. Scikit-learn Implementation
- Uses `LogisticRegression` with L2 regularization
- StandardScaler for feature normalization
- Achieved accuracy: ~72%

## Key Components

- **Sigmoid Function**: Activation function for logistic regression
- **Cost Function**: Binary cross-entropy loss with optional L2 regularization
- **Gradient Descent**: Optimization algorithm with regularization
- **Feature Scaling**: Standardization (zero mean, unit variance)
- **Evaluation Metrics**: Accuracy, confusion matrix, classification report

## Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
```

## Usage

Open and run the Jupyter notebook:

```bash
jupyter notebook main.ipynb
```

The notebook walks through:
1. Data loading and exploration
2. Feature correlation analysis
3. Train/test split (80/20)
4. Feature scaling
5. Model training (from scratch and sklearn)
6. Model evaluation and comparison

## Results

| Implementation | Accuracy |
|----------------|----------|
| From Scratch (no regularization) | ~65% |
| From Scratch (with L2 regularization) | ~70-72% |
| Scikit-learn (L2 regularization) | ~72% |

## Learning Objectives

- Understand logistic regression from first principles
- Implement gradient descent optimization
- Apply L2 regularization to prevent overfitting
- Compare custom implementation with production libraries
- Proper train/test data scaling practices
