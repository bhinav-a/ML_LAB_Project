# 1. ADD this new import
from flask import Flask, request, jsonify, render_template, send_from_directory
import pickle
import numpy as np
import pandas as pd
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load the model
model = pickle.load(open('milk_model.pkl', 'rb')) # Make sure this filename is correct

# 2. CHANGE this route
@app.route('/')
def home():
    # This will now send your HTML file
    return send_from_directory('.', 'MilkUi.html') # <-- Make sure this filename is correct

# This route stays the same
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
        
        # 3. CONVERT data to the format your model expects
        # The exact format depends on your model.
        # This example assumes all inputs are single values in a list or 2D array
        features = [
            data['ph'],
            data['temperature'],
            data['taste'],
            data['odor'],
            data['fat'],
            data['turbidity'],
            data['color']
        ]
        
        # Create a DataFrame with correct feature names
        # This MUST match the names your model was trained on
        feature_names = ['pH', 'Temprature', 'Taste', 'Odor', 'Fat ', 'Turbidity', 'Colour']
        input_data = pd.DataFrame([features], columns=feature_names)

        # Make prediction
        prediction = model.predict(input_data)
        
        # Convert prediction to a readable string (e.g., 'High', 'Medium', 'Low')
        # This depends on your model's output
        # Let's assume 'high' 'medium' 'low'
        output_map = {0: 'Low', 1: 'Medium', 2: 'High'} # <-- !!IMPORTANT!! Adjust this map
        
        # Let's assume the model outputs a number (0, 1, or 2)
        # If your model outputs 'low', 'medium', 'high' directly, you can skip the map
        quality_str = output_map.get(prediction[0], 'Unknown')
        
        return jsonify({'quality': quality_str})

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    print("Starting Python Flask server for Milk Quality API...")
    app.run(debug=True)

