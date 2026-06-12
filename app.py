from flask import Flask, request, jsonify, session, send_file
from flask_cors import CORS
import pandas as pd
import joblib
import os
import uuid
from sqlalchemy import create_engine
import io

# --- Basic Flask App Setup ---
app = Flask(__name__)
# IMPORTANT: You must set a secret key for session management to work
app.secret_key = 'a_very_secret_key_for_user_messages' 
# Enable CORS to allow requests from your Angular frontend (e.g., from http://localhost:4200)
CORS(app) 

# --- Paths and Model Loading ---
PIPELINE_PATH = os.path.join('saved_models', 'best_heart_disease_model.joblib')
TEMP_RESULTS_DIR = 'temp_results'
os.makedirs(TEMP_RESULTS_DIR, exist_ok=True)

# Load the trained machine learning model
try:
    pipeline = joblib.load(PIPELINE_PATH)
    print("✅ Prediction pipeline loaded successfully.")
except FileNotFoundError:
    print(f"❌ Error: Model pipeline not found at {PIPELINE_PATH}. Please ensure the model file exists.")
    pipeline = None

# --- Prediction Logic (No changes needed here) ---
def run_prediction(input_df):
    """Runs prediction on the input DataFrame."""
    X_predict = input_df.copy()
    probabilities = pipeline.predict_proba(X_predict)[:, 1]
    predictions = pipeline.predict(X_predict)
    
    results_df = input_df.copy()
    results_df['Heart Disease Probability'] = (probabilities * 100).round(2)
    results_df['Predicted Outcome'] = ['Presence' if pred == 1 else 'Absence' for pred in predictions]
    
    return results_df

# --- API Endpoint for Prediction ---
@app.route('/api/predict', methods=['POST'])
def predict_db():
    """
    API endpoint to handle predictions from a MySQL database.
    Accepts JSON with database credentials and returns predictions as JSON.
    """
    if pipeline is None:
        # Return a JSON error response with a 500 Internal Server Error status
        return jsonify({"error": "Model is not loaded. Please contact the administrator."}), 500

    # Get data from the JSON body of the request
    form_data = request.json
    if not form_data:
        return jsonify({"error": "No data provided in the request."}), 400

    try:
        # Construct the database URI
        db_uri = (
            f"mysql+mysqlconnector://{form_data.get('user')}:{form_data.get('password')}"
            f"@{form_data.get('host')}/{form_data.get('database_name')}"
        )
        
        # Connect to the database and run the query
        engine = create_engine(db_uri)
        query = f"SELECT * FROM {form_data.get('table_name')}"
        with engine.connect() as connection:
            input_df = pd.read_sql(query, connection)
        
        # Run the prediction
        results_df = run_prediction(input_df)
        
        # Convert the results DataFrame to a JSON-friendly format (list of records)
        results_json = results_df.to_dict(orient='records')
        
        # Return the results as a JSON response
        return jsonify({"data": results_json})

    except Exception as e:
        # Return a detailed error message
        return jsonify({"error": f"An error occurred: {e}"}), 500

if __name__ == '__main__':
    # Run the Flask app on port 5001 in debug mode
    app.run(debug=True, port=5001)
