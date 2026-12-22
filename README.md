# HOSE-NCV - PCOS Risk Predictor App

A testing app for the **HOSE-NCV** hybrid ensemble model, which estimates the risk of Polycystic Ovarian Syndrome (PCOS) from symptoms and basic body measurements.

**Hosted app:** https://huggingface.co/spaces/Sapphire-Moon/pcos-risk-predictor
**Direct link:** https://sapphire-moon-pcos-risk-predictor.hf.space

## What it does

Takes input: age, weight, height, menstrual cycle details, and symptoms. 

The app calculates BMI, runs the trained HOSE-NCV model based on the Rotterdam Criteria, and displays a probability of high or low risk.

## Dataset note

Not all data from the source dataset was used to build this app since it is a testing version of the model only.

## Disclaimer

This is a research and testing app. It is not a medical device, and its output is not a diagnosis. Please see a qualified doctor for any PCOS evaluation.

## Files

- `app.py`: Gradio interface and prediction function
- `hose_ncv_model.pkl`: trained HOSE-NCV model
- `feature_columns.pkl`: input feature order expected by the model
- `threshold.pkl`: decision threshold for the high or low risk label
- `requirements.txt`: Python packages
- `runtime.txt`: Python version (3.11)

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

Use Python 3.11, as set in `runtime.txt`.