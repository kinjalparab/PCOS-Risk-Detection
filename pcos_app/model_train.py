import io
import json
import re
import zipfile
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
MODEL_DIR = BASE_DIR / 'models'
MODEL_DIR.mkdir(exist_ok=True)

MODEL_FEATURES = [
    'age_yrs',
    'bmi',
    'cycle_r_i',
    'cycle_length_days',
    'weight_gain_y_n',
    'hair_growth_y_n',
    'skin_darkening_y_n',
    'hair_loss_y_n',
    'pimples_y_n',
    'fast_food_y_n',
    'reg_exercise_y_n',
]

DISPLAY_LABELS = {
    'age_yrs': 'Age (years)',
    'weight_kg': 'Weight (kg)',
    'height_cm': 'Height (cm)',
    'bmi': 'BMI',
    'cycle_r_i': 'Cycle Type',
    'cycle_length_days': 'Cycle Length (days)',
    'weight_gain_y_n': 'Recent Weight Gain',
    'hair_growth_y_n': 'Excess Facial/Body Hair',
    'skin_darkening_y_n': 'Skin Darkening',
    'hair_loss_y_n': 'Hair Fall / Hair Thinning',
    'pimples_y_n': 'Frequent Pimples / Acne',
    'fast_food_y_n': 'Frequent Fast Food Intake',
    'reg_exercise_y_n': 'Do You Exercise Regularly?',
}


def normalize_col(name: str) -> str:
    name = str(name).strip().lower()
    name = name.replace('(y/n)', '_y_n')
    name = name.replace('(yrs)', '_yrs')
    name = name.replace('(kg)', '_kg')
    name = name.replace('(cm)', '_cm')
    name = name.replace('(bpm)', '_bpm')
    name = name.replace('(breaths/min)', '_breaths_min')
    name = name.replace('(g/dl)', '_g_dl')
    name = name.replace('(days)', '_days')
    name = name.replace('(miu/ml)', '_miu_ml')
    name = name.replace('(miu/l)', '_miu_l')
    name = name.replace('(ng/ml)', '_ng_ml')
    name = name.replace('(mg/dl)', '_mg_dl')
    name = name.replace('(inch)', '_inch')
    name = name.replace('(mmhg)', '_mmhg')
    name = name.replace('(mm)', '_mm')
    name = name.replace(':', '_')
    name = name.replace('/', '_')
    name = name.replace('.', '')
    name = name.replace('-', '_')
    name = re.sub(r'\s+', '_', name)
    name = re.sub(r'[^a-z0-9_]', '', name)
    name = re.sub(r'_+', '_', name).strip('_')

    manual = {
        'age_yrs': 'age_yrs',
        'heightcm': 'height_cm',
        'pcos_y_n': 'pcos_y_n',
        'pregnant_y_n': 'pregnant_y_n',
        'i_beta_hcg_miu_ml': 'i_beta_hcg_miu_ml',
        'ii_beta_hcg_miu_ml': 'ii_beta_hcg_miu_ml',
        'waist_hip_ratio': 'waist_hip_ratio',
        'bp_systolic_mmhg': 'bp_systolic_mmhg',
        'bp_diastolic_mmhg': 'bp_diastolic_mmhg',
        'avg_f_size_l_mm': 'avg_f_size_l_mm',
        'avg_f_size_r_mm': 'avg_f_size_r_mm',
        'cycle_r_i': 'cycle_r_i',
        'cycler_i': 'cycle_r_i',
        'regexercise_y_n': 'reg_exercise_y_n',
        'blood_group': 'blood_group',
        'no_of_aborptions': 'no_of_abortions',
        'follicle_no_l': 'follicle_no_l',
        'follicle_no_r': 'follicle_no_r',
    }
    return manual.get(name, name)


def load_datasets():
    frames = []
    zip1 = DATA_DIR / 'archive.zip'
    zip2 = DATA_DIR / 'archive (1).zip'

    with zipfile.ZipFile(zip1) as z:
        with z.open('PCOS_extended_dataset.csv') as f:
            ext = pd.read_csv(f)
            frames.append(ext)

    with zipfile.ZipFile(zip2) as z:
        data = z.read('PCOS_data_without_infertility.xlsx')
        full = pd.read_excel(io.BytesIO(data), sheet_name='Full_new')
        full = full.loc[:, ~full.columns.astype(str).str.contains('^Unnamed')]
        frames.append(full)

    cleaned_frames = []
    for df in frames:
        df = df.copy()
        df.columns = [normalize_col(c) for c in df.columns]
        cleaned_frames.append(df)

    ext, full = cleaned_frames[0], cleaned_frames[1]
    df = pd.concat([ext, full], ignore_index=True, sort=False)

    for col in ['sl_no', 'patient_file_no']:
        if col in df.columns:
            df.drop(columns=col, inplace=True)

    if 'pcos_y_n' not in df.columns:
        raise ValueError('Target column pcos_y_n not found after cleaning.')

    df = df[df['pcos_y_n'].notna()].copy()
    df['pcos_y_n'] = pd.to_numeric(df['pcos_y_n'], errors='coerce')
    df = df[df['pcos_y_n'].isin([0, 1])].copy()

    for col in df.columns:
        if col == 'pcos_y_n':
            continue
        if col == 'cycle_r_i':
            df[col] = df[col].astype(str).str.strip().str.upper().replace({'REGULAR': 'R', 'IRREGULAR': 'I'})
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce') if col != 'cycle_r_i' else df[col]

    if 'bmi' not in df.columns and {'weight_kg', 'height_cm'}.issubset(df.columns):
        df['bmi'] = df['weight_kg'] / ((df['height_cm'] / 100) ** 2)

    final_cols = ['pcos_y_n'] + [c for c in MODEL_FEATURES if c in df.columns]
    df = df[final_cols].copy()
    return df


def train_and_save():
    df = load_datasets()
    X = df.drop(columns=['pcos_y_n'])
    y = df['pcos_y_n'].astype(int)

    categorical_cols = ['cycle_r_i']
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), numeric_cols),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore'))
            ]), categorical_cols),
        ]
    )

    model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced'
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'roc_auc': float(roc_auc_score(y_test, y_prob)),
        'classification_report': classification_report(y_test, y_pred, output_dict=True),
        'features_used': list(X.columns),
        'training_rows': int(len(X_train)),
        'testing_rows': int(len(X_test)),
        'total_rows': int(len(X)),
        'model_note': 'Symptom-focused reduced-input PCOS screening model',
    }

    joblib.dump(model, MODEL_DIR / 'pcos_pipeline.pkl')
    with open(MODEL_DIR / 'model_info.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    with open(MODEL_DIR / 'field_labels.json', 'w', encoding='utf-8') as f:
        json.dump(DISPLAY_LABELS, f, indent=2)

    print('Training complete.')
    print(json.dumps({k: v for k, v in metrics.items() if k not in ['classification_report', 'features_used']}, indent=2))


if __name__ == '__main__':
    train_and_save()
