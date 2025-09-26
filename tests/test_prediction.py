# tests/test_prediction.py
import pytest, json
from unittest.mock import patch
from src.predict_api import app

class DummyModel:
    def predict(self, X): return [1]
    def predict_proba(self, X): return [[0.1, 0.9]]

class DummyScaler:
    def transform(self, X): return X

@pytest.fixture(autouse=True)
def mock_artifacts(monkeypatch):
    monkeypatch.setattr('src.predict_api.joblib.load', lambda path: DummyScaler() if 'scaler' in path else DummyModel())

@pytest.fixture
def client():
    app.config['TESTING'] = True
    return app.test_client()

def test_predict(client):
    resp = client.post('/predict',
           data=json.dumps({'age':30,'estimated_salary':80000}),
           content_type='application/json')
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['will_purchase'] is True
    assert data['probability'] == '0.90'

