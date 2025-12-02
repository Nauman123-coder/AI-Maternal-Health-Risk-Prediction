# ai_risk_scoring_app.py

import gradio as gr
import joblib
import pandas as pd
import numpy as np

# --- 1. Load the Model ---
try:
    # Load the Random Forest model (risk_model.joblib)
    rf_model = joblib.load(r'E:\AI in Medical Diagnosis\Maternal Risk Model\rf_risk_model.joblib')
    print("Random Forest model loaded successfully.")
except FileNotFoundError:
    print("Error: risk_model.joblib not found. Ensure you run Task 2 first.")
    # Exit or use a placeholder/dummy model if in a real script
    rf_model = None 


# --- 2. Define the Prediction Function ---
def predict_risk(age, systolicbp, diastolicbp, bs, bodytemp, heartrate):
    """
    Predicts maternal health risk using the loaded Random Forest model.
    Inputs are raw patient values.
    """
    if rf_model is None:
        return "Model not loaded. Please train the model in the notebook first."

    # Create a DataFrame from the inputs
    # NOTE: The features must be in the same order as they were trained on:
    # Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate
    input_data = pd.DataFrame([[age, systolicbp, diastolicbp, bs, bodytemp, heartrate]],
                              columns=['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate'])
    
    # The RF model was trained on UN-SCALED data, so we use the raw input directly.
    
    # Predict the risk level (0 or 1)
    prediction = rf_model.predict(input_data)[0]
    
    # Convert prediction to a human-readable label
    if prediction == 1:
        risk_label = "High Risk"
    else:
        risk_label = "Low Risk"
        
    # Get probability for the High Risk class (1)
    # The predict_proba output is [[prob_0, prob_1]]
    probability = rf_model.predict_proba(input_data)[0][1]
    
    # Return a formatted string
    return f"Predicted Risk: **{risk_label}** (Confidence: {probability:.2f})"

# --- 3. Create the Gradio Interface ---
# Define input components based on the dataset features
inputs = [
    gr.Slider(minimum=10, maximum=70, value=30, label="Age (years)"),
    gr.Slider(minimum=70, maximum=180, value=120, label="Systolic Blood Pressure (mmHg)"),
    gr.Slider(minimum=40, maximum=120, value=80, label="Diastolic Blood Pressure (mmHg)"),
    gr.Slider(minimum=6.0, maximum=20.0, step=0.1, value=7.0, label="Blood Sugar (mmol/L)"),
    gr.Slider(minimum=96.0, maximum=104.0, step=0.1, value=98.0, label="Body Temperature (°F)"),
    gr.Slider(minimum=60, maximum=100, value=75, label="Heart Rate (bpm)")
]

# Define the output component
output = gr.Markdown(label="Maternal Health Risk Prediction")

# Create the interface
if rf_model is not None:
    app = gr.Interface(
        fn=predict_risk,
        inputs=inputs,
        outputs=output,
        title="🤰 AI-Based Maternal Health Risk Predictor",
        description="Enter the patient's clinical parameters to predict the maternal health risk level (High Risk or Low Risk).",
        examples=[
            [25, 130, 80, 15, 98, 86], # Example for High Risk
            [35, 120, 60, 6.1, 98, 76]  # Example for Low Risk
        ]
    )

app.launch(share=True) # Use share=True to get a public link




