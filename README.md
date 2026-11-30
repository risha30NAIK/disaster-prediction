# Environmental Disaster Prediction and Alert System

A Flask web application that classifies conditions as **safe** or **disaster** from
rainfall, river level, ground vibration, temperature and humidity.

## Features
- Manual entry or photo upload (Tesseract OCR)
- User login and prediction history
- Comparison of five scikit-learn classifiers

## Setup
Install Tesseract OCR on your computer, then run:

```bash
python -m venv venv
venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python generate_dataset.py
python train_model.py
python app.py
```

## Note on the data
The dataset is synthetic. A record is labeled disaster when at least two readings
exceed fixed thresholds, so model scores do not represent real-world performance.
