# Cardiovascular Disease Prediction

A machine learning project that predicts the presence of cardiovascular disease using multiple algorithms including Neural Networks, Logistic Regression, and XGBoost.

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

The project includes multiple machine learning implementations:

### 1. Neural Network Implementation
- Deep learning model using TensorFlow/Keras
- Dense layers with ReLU activation
- Dropout regularization to prevent overfitting
- Adam optimizer for training
- Binary cross-entropy loss function

### 2. Logistic Regression
- Custom implementation with gradient descent
- Scikit-learn implementation with L2 regularization
- Feature scaling using standardization
- Custom cost function (binary cross-entropy)
- Achieved accuracy: ~72%

### 3. XGBoost
- Gradient boosting implementation
- Optimized hyperparameters for classification
- Robust to outliers and non-linear relationships
- High predictive performance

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
tensorflow
xgboost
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

| Model | Accuracy |
|-------|----------|
| Logistic Regression (From Scratch) | ~65-72% |
| Logistic Regression (Scikit-learn) | ~72% |
| Neural Network | [Run notebook to see] |
| XGBoost | [Run notebook to see] |

## Notebook Structure

- **main.ipynb**: Contains implementations of Logistic Regression and XGBoost
- **NN_implementation.ipynb**: Dedicated Neural Network implementation using TensorFlow/Keras

## Learning Objectives

- Understand and implement multiple classification algorithms
- Build neural networks for deep learning classification
- Implement gradient boosting with XGBoost
- Compare performance across different model architectures
- Apply regularization techniques to prevent overfitting
- Proper train/test data scaling practices
- Model evaluation and hyperparameter tuning
