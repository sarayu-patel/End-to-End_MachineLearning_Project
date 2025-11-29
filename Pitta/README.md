🫀 Heart Disease Prediction – End-to-End Machine Learning Pipeline

This project demonstrates a complete end-to-end machine learning workflow, starting from data cleaning all the way to FastAPI deployment. The goal is to predict whether a patient has heart disease based on clinical attributes.

📌 Project Overview

This project covers:

-Dataset Cleaning
-Exploratory Data Analysis (EDA)
-Feature Engineering
-Model Training (Random Forest & Logistic Regression)
-Model Comparison
-Saving the Best Model
-Deployment with FastAPI
-API Testing

This pipeline follows a production-like workflow, ensuring clean, reproducible, and scalable machine learning code.

📂 Project Structure
project/
│
├── data/
│   ├── raw/heart.csv
│   └── processed/heart_clean.csv
│
├── models/
│   ├── heart_disease_model.pkl
│   └── comparison_metrics.csv
│
├── src/
│   ├── train.py
│   ├── app.py
│  
│
├── images/
│   ├── target_distribution.png
│   ├── correlation_heatmap.png
│   └── logistic_regression_metrics.png
│
├── README.md
└── requirements.txt


📊 Dataset Details
Dataset Name: Heart Disease
Records: 303
Features: 14
Target: target (0 = No Heart Disease, 1 = Heart Disease)
The dataset contains both numerical and categorical variables.

🧹 Data Cleaning

Performed cleaning steps include:
Handling missing values
Removing duplicates
Fixing incorrect data types
Outlier treatment (IQR method)
Saving cleaned dataset as heart_clean.csv

🔍 Exploratory Data Analysis (EDA)

Several visualizations were created:
Target distribution
Correlation heatmap
Age distribution

Age vs target boxplot

Cholesterol & Thalach distributions
Chest pain vs target
Key Insights:
Chest pain type (CP) strongly correlates with heart disease
Higher age and oldpeak values indicate higher risk
Males show slightly higher heart disease rate
Thalach (maximum heart rate) is an important differentiating feature

⚙️ Feature Engineering

One-Hot Encoding for categorical columns
Label Encoding for binary columns
StandardScaler for numerical columns
All transformations combined into a ColumnTransformer Pipeline
Ensures consistent preprocessing during both training and inference

🤖 Model Training

Two models were trained:
Random Forest Classifier
Logistic Regression

Training was done using an 80/20 train-test split.
Both models were wrapped in pipelines for automated preprocessing.

🏆 Model Evaluation
Model	Accuracy	Precision	Recall	F1-Score	ROC-AUC
Random Forest	0.8852	0.8800	0.9000	0.8899	0.9312
Logistic Regression	0.8360	0.8200	0.8400	0.8298	0.8924
✔ Best Model: Random Forest Classifier

The best model was saved as:
models/heart_disease_model.pkl

🚀 API Deployment (FastAPI)
The model is deployed using FastAPI.

Endpoint:
POST /predict

Request Body Example:
{
  "age": 52,
  "sex": 1,
  "cp": 0,
  "trestbps": 125,
  "chol": 212,
  "fbs": 0,
  "restecg": 1,
  "thalach": 168,
  "exang": 0,
  "oldpeak": 1.0,
  "slope": 2,
  "ca": 2,
  "thal": 3
}

Response Example:
{
  "prediction": 0
}

Open API Docs automatically available at:

http://127.0.0.1:8000/docs

🧪 Run Locally
✔ Create virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

✔ Install dependencies
pip install -r requirements.txt

✔ Train the model
python src/train.py

✔ Start FastAPI
uvicorn app:app --reload

🧩 Tech Stack

Python
Pandas, NumPy
Scikit-learn
Matplotlib, Seaborn
FastAPI
Joblib

🧠 Challenges & Learnings

Challenges:

Balancing preprocessing for mixed data types
Choosing appropriate models and metrics
Understanding model interpretability
Ensuring reproducibility with pipelines


Learnings:

Importance of EDA before modeling
How preprocessing affects model performance
Model comparison using multiple metrics
Saving and loading ML pipelines
Deploying models using REST APIs


🎯 Conclusion

This project demonstrates a full end-to-end ML workflow, from raw data to a live API.
It showcases strong understanding of data preprocessing, model evaluation.