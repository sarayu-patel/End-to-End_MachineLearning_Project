import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load Clean Data
df = pd.read_csv('../data/processed/heart_clean.csv')

# 2. Split Features (X) and Target (y)
X = df.drop('target', axis=1)
y = df['target']

# 3. Define Numerical and Categorical columns
numerical_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

# 4. Create Preprocessing Pipeline
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# 5. Define TWO Models (RF + LR)
models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=2000, solver="liblinear")
}

# 6. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

results = {}

# 7. Train & Evaluate Both Models
for name, clf in models.items():
    print(f"\nTraining {name}...")
    
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n{name} Results:")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    results[name] = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "model_obj": model
    }

# 8. Compare Models
print("\n=== Model Comparison Table ===")
for name, metrics in results.items():
    print(f"{name}: Acc={metrics['accuracy']:.4f}, "
          f"Prec={metrics['precision']:.4f}, "
          f"Rec={metrics['recall']:.4f}, "
          f"F1={metrics['f1']:.4f}")

# 9. Save the BEST Model
best_model_name = max(results, key=lambda x: results[x]["f1"])
best_model = results[best_model_name]["model_obj"]

joblib.dump(best_model, '../models/heart_disease_model.pkl')
print(f"\nBest model saved: {best_model_name} → models/heart_disease_model.pkl")
