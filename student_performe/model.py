import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model_terbaik.pkl')
SCALER_PATH = os.path.join(os.path.dirname(__file__), 'scaler.pkl')

FEATURE_COLS = [
    'age', 'studytime', 'failures', 'absences',
    'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health',
    'Medu', 'Fedu', 'traveltime',
    'G1', 'G2',
    'sex_M', 'address_U', 'internet_yes', 'higher_yes'
]

def get_features_target(df: pd.DataFrame):
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available]
    y = df['passed']
    return X, y

def train_models(df: pd.DataFrame):
    X, y = get_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(probability=True, random_state=42)
    }

    results = {}
    best_name = None
    best_acc = 0
    best_model = None

    for name, model in models.items():
        model.fit(X_train_sc, y_train)
        y_pred = model.predict(X_test_sc)
        acc = accuracy_score(y_test, y_pred)
        results[name] = {
            'accuracy': acc,
            'model': model,
            'report': classification_report(y_test, y_pred, output_dict=True)
        }
        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_model = model

    # Save best model and scaler
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    return results, best_name, best_acc, scaler

def load_model():
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    return None, None

def predict_student(input_data: dict, model, scaler):
    feature_order = [c for c in FEATURE_COLS]
    row = [input_data.get(f, 0) for f in feature_order]
    X = np.array(row).reshape(1, -1)
    X_sc = scaler.transform(X)
    pred = model.predict(X_sc)[0]
    proba = model.predict_proba(X_sc)[0]
    return int(pred), float(max(proba))
