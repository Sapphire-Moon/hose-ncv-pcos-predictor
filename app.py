# app.py
import gradio as gr
import pandas as pd
import numpy as np
import joblib

# =====================================================
# LOAD TRAINED FILES
# =====================================================
# Ensure these files are in the root directory of your Space
model = joblib.load("hose_ncv_model.pkl")
features = joblib.load("feature_columns.pkl")
threshold = joblib.load("threshold.pkl")

# =====================================================
# PREDICTION FUNCTION
# =====================================================
def predict_pcos(age, weight, height, cycle, cycle_length, weight_gain, 
                 hair_growth, skin_darkening, hair_loss, pimples, fast_food, exercise):

    # Calculate BMI
    bmi = weight / ((height / 100) ** 2)

    # Create Input DataFrame - Must match 'features' list exactly
    input_values = [
        age, weight, height, bmi, cycle, cycle_length, 
        weight_gain, hair_growth, skin_darkening, 
        hair_loss, pimples, fast_food, exercise
    ]
    
    input_data = pd.DataFrame([input_values], columns=features)

    # Prediction using the HOSE-NCV ensemble
    probability = model.predict_proba(input_data)[0][1]
    prediction = 1 if probability >= threshold else 0
    risk_percent = round(probability * 100, 2)

    if prediction == 1:
        return f"🔴 HIGH RISK OF PCOS\n\nRisk Probability: {risk_percent}%\n\n" \
               "Recommended Actions:\n• Consult a gynecologist\n• Maintain healthy weight\n" \
               "• Exercise regularly\n• Reduce processed foods"
    else:
        return f"🟢 LOW RISK OF PCOS\n\nRisk Probability: {risk_percent}%\n\n" \
               "Recommendations:\n• Maintain healthy lifestyle\n• Monitor symptoms periodically"

# =====================================================
# UI DESIGN
# =====================================================
with gr.Blocks() as demo:
    gr.Markdown("# 🩺 AI-Powered PCOS Risk Predictor")
    gr.Markdown("Predict potential PCOS risk using clinical symptoms and the HOSE-NCV model.")

    with gr.Row():
        with gr.Column():
            age = gr.Slider(15, 50, value=25, step=1, label="Age")
            weight = gr.Slider(30, 150, value=60, step=1, label="Weight (kg)")
            height = gr.Slider(120, 200, value=160, step=1, label="Height (cm)")
            cycle = gr.Radio(choices=[("Irregular", 0), ("Regular", 1)], value=0, label="Menstrual Cycle")
            cycle_length = gr.Slider(15, 90, value=30, step=1, label="Cycle Length (days)")
            
            with gr.Group():
                weight_gain = gr.Radio(choices=[("No", 0), ("Yes", 1)], value=0, label="Recent Weight Gain?")
                hair_growth = gr.Radio(choices=[("No", 0), ("Yes", 1)], value=0, label="Excess Hair Growth?")
                skin_darkening = gr.Radio(choices=[("No", 0), ("Yes", 1)], value=0, label="Skin Darkening?")
                hair_loss = gr.Radio(choices=[("No", 0), ("Yes", 1)], value=0, label="Hair Loss?")
                pimples = gr.Radio(choices=[("No", 0), ("Yes", 1)], value=0, label="Frequent Pimples?")
                fast_food = gr.Radio(choices=[("No", 0), ("Yes", 1)], value=0, label="Fast Food Intake?")
                exercise = gr.Radio(choices=[("No", 0), ("Yes", 1)], value=1, label="Regular Exercise?")

            predict_btn = gr.Button("Predict PCOS Risk", variant="primary")

        with gr.Column():
            output = gr.Textbox(label="Prediction Result", lines=12)

    predict_btn.click(
        fn=predict_pcos,
        inputs=[age, weight, height, cycle, cycle_length, weight_gain, 
                hair_growth, skin_darkening, hair_loss, pimples, fast_food, exercise],
        outputs=output
    )

# Theme and Launch settings fixed for Gradio 6.0
demo.launch(theme=gr.themes.Soft())