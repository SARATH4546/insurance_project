import os, joblib
from flask import Flask, request, jsonify
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
app = Flask(__name__)

def get_artifacts():
    scaler = joblib.load(os.getenv('SCALER_PATH'))
    model  = joblib.load(os.getenv('MODEL_PATH'))
    return scaler, model

class Customer(BaseModel):
    age: int
    estimated_salary: float

@app.route('/predict', methods=['POST'])
def predict():
    scaler, model = get_artifacts()
    data  = Customer(**request.json)
    X     = [[data.age, data.estimated_salary]]
    Xs    = scaler.transform(X)
    pred  = model.predict(Xs)[0]
    proba = model.predict_proba(Xs)[0][1]
    return jsonify({'will_purchase': bool(pred), 'probability': f"{proba:.2f}"})
if __name__ == '__main__':
    # For development, enable debug and automatic reload:
    app.run(host='0.0.0.0', port=5000, debug=True)
