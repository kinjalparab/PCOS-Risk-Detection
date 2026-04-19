# AI-Based Early PCOS Risk Detection Tool

This project uses the uploaded PCOS datasets to train a machine learning model and provides:
- PCOS risk prediction
- Risk level analysis
- General lifestyle and symptom-based suggestions
- Doctor follow-up guidance
- Frontend + backend with Flask

## Project structure

- `model_train.py` -> loads datasets, cleans them, trains the ML model, saves artifacts
- `app.py` -> Flask backend
- `templates/index.html` -> frontend
- `static/style.css` -> styling
- `utils.py` -> risk labels and recommendation logic
- `requirements.txt` -> dependencies

## Dataset usage

This project uses both uploaded archives:
1. `archive.zip` -> `PCOS_extended_dataset.csv`
2. `archive (1).zip` -> `PCOS_data_without_infertility.xlsx` and `PCOS_infertility.csv`

The infertility CSV is used to fill matching lab values where possible, and the main datasets are combined for training.

## How to run in VS Code

### 1. Create folder
Copy the project folder into your system.

### 2. Open terminal in VS Code
Run:

```bash
pip install -r requirements.txt
```

### 3. Put the uploaded zip files inside the `data` folder
Expected files:
- `data/archive.zip`
- `data/archive (1).zip`

### 4. Train the model
```bash
python model_train.py
```

### 5. Start the Flask app
```bash
python app.py
```

### 6. Open browser
Open:

```text
http://127.0.0.1:5000
```

## Important note

This app is only for educational screening and project demonstration. It is **not** a final medical diagnosis system.
