"""
House Price Prediction Web Application
Refactored Flask application for house price prediction.
"""

import os
import traceback
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

# Initialize Flask App
app = Flask(__name__)

# Configuration constants
MODEL_DIR = 'models'
ARTIFACT_FILES = {
    'model': 'price_model.joblib',
    'scaler': 'scaler.joblib',
    'label_encoders': 'label_encoders.joblib',
    'feature_names': 'feature_names.joblib',
    'metrics': 'model_metrics.joblib'
}

# Container for ML artifacts
ml_resources = {}

def load_model_artifacts():
    """
    Load the trained model and preprocessing artifacts into memory.
    Returns: bool indicating success
    """
    print("System: Loading ML artifacts...")
    
    try:
        # Validate existence and load
        for key, filename in ARTIFACT_FILES.items():
            path = os.path.join(MODEL_DIR, filename)
            
            if not os.path.exists(path):
                raise FileNotFoundError(f"Artifact not found: {path}")
            
            ml_resources[key] = joblib.load(path)
            
        print("✓ Model and artifacts loaded successfully")
        return True
        
    except Exception as e:
        print(f"CRITICAL ERROR: Failed to load model artifacts.\nDetails: {str(e)}")
        traceback.print_exc()
        print("Hint: Run 'model_development.py' to generate necessary files.")
        return False

# Initialize artifacts on startup
model_ready = load_model_artifacts()

@app.route('/')
def index():
    """Render the main page"""
    if not model_ready:
        return "Error: Model not loaded. Please run model_development.py first.", 500
    
    return render_template('index.html', metrics=ml_resources.get('metrics'))

@app.route('/predict', methods=['POST'])
def predict():
    """
    Make a prediction based on user input
    """
    if not model_ready:
        return jsonify({'error': 'Model not initialized'}), 500

    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No input data provided'}), 400
        
        # 1. Extract Features
        try:
            overall_qual = float(data.get('overall_qual', 0))
            gr_liv_area = float(data.get('gr_liv_area', 0))
            total_bsmt_sf = float(data.get('total_bsmt_sf', 0))
            garage_cars = float(data.get('garage_cars', 0))
            year_built = float(data.get('year_built', 0))
            neighborhood = data.get('neighborhood')
        except (ValueError, TypeError):
            return jsonify({'error': 'Invalid data types in input'}), 400

        # 2. Validate Inputs
        if not neighborhood:
            return jsonify({'error': 'Neighborhood is required'}), 400
            
        # Range validation
        if not (1 <= overall_qual <= 10):
            return jsonify({'error': 'Overall Quality must be between 1 and 10'}), 400
        if gr_liv_area < 0:
            return jsonify({'error': 'GrLivArea must be positive'}), 400
        if total_bsmt_sf < 0:
            return jsonify({'error': 'TotalBsmtSF must be positive'}), 400
        if not (0 <= garage_cars <= 5):
            return jsonify({'error': 'Garage Cars must be between 0 and 5'}), 400
        if not (1800 <= year_built <= 2024):
            return jsonify({'error': 'Year Built must be between 1800 and 2024'}), 400
        
        # 3. Preprocess Features
        # Handle Categorical Encoding
        try:
            neighborhood_encoded = ml_resources['label_encoders']['Neighborhood'].transform([neighborhood])[0]
        except ValueError:
             return jsonify({'error': f'Unknown neighborhood: {neighborhood}'}), 400

        # Create feature array (Order must match training)
        features = np.array([[
            overall_qual,
            gr_liv_area,
            total_bsmt_sf,
            garage_cars,
            year_built,
            neighborhood_encoded
        ]])
        
        # Scale Features
        features_scaled = ml_resources['scaler'].transform(features)
        
        # 4. Predict
        prediction = ml_resources['model'].predict(features_scaled)[0]
        prediction = max(0, float(prediction))  # Ensure non-negative price
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'formatted_price': f"${prediction:,.2f}"
        })
        
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/neighborhoods', methods=['GET'])
def get_neighborhoods():
    """Return list of available neighborhoods"""
    if not model_ready:
         return jsonify({'error': 'Model not loaded'}), 500

    try:
        neighborhoods = list(ml_resources['label_encoders']['Neighborhood'].classes_)
        neighborhoods.sort()
        return jsonify({'neighborhoods': neighborhoods})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/metrics', methods=['GET'])
def get_metrics():
    """Return model metrics"""
    if not model_ready:
         return jsonify({'error': 'Model not loaded'}), 500

    try:
        m = ml_resources['metrics']
        return jsonify({
            'MAE': float(m.get('MAE', 0)),
            'RMSE': float(m.get('RMSE', 0)),
            'R2': float(m.get('R2', 0))
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n" + "="*50)
    print("HOUSE PRICE PREDICTION WEB APPLICATION (ACTIVE)")
    print("="*50)
    
    if model_ready:
        print("\nStarting Flask server...")
        print("URL: http://localhost:5000")
        print("Ctrl+C to stop.")
        app.run(debug=True, host='127.0.0.1', port=5000)
    else:
        print("\n✗ Application failed to start due to missing artifacts.")