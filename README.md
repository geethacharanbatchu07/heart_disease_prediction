# Heart Disease Prediction

A Flask web application that predicts heart disease using a Random Forest machine learning model.

## Features
- User-friendly web interface
- Predicts heart disease risk based on medical parameters
- Uses pre-trained Random Forest classifier
- Shows prediction confidence percentage

## Requirements
- Python 3.8+
- Flask
- pandas
- numpy
- scikit-learn
- joblib
- gunicorn

## Installation

1. Clone the repository:
```bash
git clone https://github.com/geethacharanbatchu07/heart_disease_prediction.git
cd heart_disease_prediction
```

2. Create virtual environment:
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1  # On Windows
# or
source .venv/bin/activate   # On Linux/Mac
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running Locally

```bash
python app.py
```

Then open `http://localhost:5000` in your browser.

## Deployment

This app is configured for deployment on Render. The `Procfile` contains the deployment command.

## Model Files
- `random_forest_model.joblib` - Pre-trained Random Forest model
- `standard_scaler.joblib` - Feature scaler for normalization
