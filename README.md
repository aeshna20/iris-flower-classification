# 🌸 Iris Flower Classification

A machine learning classification project that predicts the species of an Iris flower from its physical measurements.

## 🎯 Project Objective

The goal of this project is to build and deploy a complete machine learning pipeline:

Dataset → EDA → Model Training → Evaluation → Model Selection → Prediction → Web Application

## 🌸 Iris Species

The model predicts one of three species:

- Setosa
- Versicolor
- Virginica

## 📊 Features

The model uses four input features:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

## 🔬 Exploratory Data Analysis

EDA was performed to understand:

- Dataset structure
- Feature distributions
- Feature relationships
- Correlations
- Class separation

The pairplot showed that Setosa is relatively easy to distinguish, while Versicolor and Virginica have more overlap.

## 🤖 Models Evaluated

The following classification algorithms were tested:

| Model | Mean CV Accuracy |
|---|---:|
| Logistic Regression | 97.33% |
| KNN | 97.33% |
| Random Forest | 96.67% |
| Decision Tree | 95.33% |

### Final Model

Logistic Regression was selected because it achieved the highest cross-validation accuracy, tied with KNN, while providing a simple and interpretable baseline.

## 🧪 Evaluation

The final evaluation included:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- 5-fold Cross-Validation

## 🏗️ Project Structure

```text
IRIS_CLASSIFICATION/
│
├── models/
│   └── iris_model.pkl
│
├── notebooks/
│   └── iris_analysis.ipynb
│
├── src/
│   └── predict.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore