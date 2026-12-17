import pandas as pd
import numpy as np
import os

RAW_PATH = os.path.join(os.path.dirname(__file__), 'data', 'student_data.csv')
CLEAN_PATH = os.path.join(os.path.dirname(__file__), 'data', 'student_data_clean.csv')

def load_raw_data():
    df = pd.read_csv(RAW_PATH)
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # 1. Drop duplicates
    df = df.drop_duplicates()

    # 2. Drop rows with all NaN
    df = df.dropna(how='all')

    # 3. Fill missing numeric columns with median
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # 4. Fill missing categorical with mode
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])

    # 5. Remove outliers using IQR for G1, G2, G3
    for col in ['G1', 'G2', 'G3']:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            df = df[(df[col] >= lower) & (df[col] <= upper)]

    # 6. Clip absences to reasonable range
    if 'absences' in df.columns:
        df['absences'] = df['absences'].clip(0, 93)

    # 7. Encode binary categorical features
    if 'sex' in df.columns:
        df['sex_M'] = (df['sex'] == 'M').astype(int)
    if 'address' in df.columns:
        df['address_U'] = (df['address'] == 'U').astype(int)
    if 'internet' in df.columns:
        df['internet_yes'] = (df['internet'] == 'yes').astype(int)
    if 'higher' in df.columns:
        df['higher_yes'] = (df['higher'] == 'yes').astype(int)

    # 8. Create target variable
    if 'G3' in df.columns:
        df['passed'] = (df['G3'] >= 10).astype(int)

    # 9. Keep only relevant columns
    feature_cols = [
        'age', 'studytime', 'failures', 'absences',
        'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health',
        'Medu', 'Fedu', 'traveltime',
        'G1', 'G2', 'G3',
        'sex_M', 'address_U', 'internet_yes', 'higher_yes',
        'passed'
    ]
    existing = [c for c in feature_cols if c in df.columns]
    df_clean = df[existing].reset_index(drop=True)

    return df_clean

def run_cleaning():
    df_raw = load_raw_data()
    df_clean = clean_data(df_raw)
    df_clean.to_csv(CLEAN_PATH, index=False)
    return df_raw, df_clean

def load_clean_data():
    if not os.path.exists(CLEAN_PATH):
        run_cleaning()
    return pd.read_csv(CLEAN_PATH)
