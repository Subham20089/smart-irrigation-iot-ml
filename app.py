from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the saved model and scaler
model = joblib.load("stacked_soil_moisture_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values from the form
        soil_temp = float(request.form['soil_temp'])
        air_temp = float(request.form['air_temp'])
        air_humidity = float(request.form['air_humidity'])
        rainfall = float(request.form['rainfall'])

        # Prepare input and scale
        input_data = np.array([[soil_temp, air_temp, air_humidity, rainfall]])
        input_scaled = scaler.transform(input_data)

        # Make prediction
        prediction = model.predict(input_scaled)[0]
        prediction = round(prediction, 2)

        return render_template('index.html', result=f"Predicted Soil Moisture: {prediction}%")
    
    except Exception as e:
        # Print error to console for debugging
        print("Error during prediction:", e)
        return render_template('index.html', result="Invalid input. Please enter valid numbers.")

if __name__ == '__main__':
    app.run(debug=True)
