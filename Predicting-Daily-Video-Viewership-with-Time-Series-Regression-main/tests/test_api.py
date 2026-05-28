import json
import pytest

from app import app


def test_predict_endpoint_returns_prediction():
	client = app.test_client()
	payload = {"yesterday_views": 120, "week_ago_views": 100}
	resp = client.post("/predict", json=payload)
	assert resp.status_code == 200
	data = resp.get_json()
	assert "prediction" in data
	assert isinstance(data["prediction"], (int, float))


def test_predict_invalid_input_returns_400():
	client = app.test_client()
	# missing fields (friendly names)
	resp = client.post("/predict", json={"yesterday_views": 100})
	assert resp.status_code == 400
	data = resp.get_json()
	assert "error" in data

	# wrong types (friendly names)
	resp = client.post("/predict", json={"yesterday_views": "abc", "week_ago_views": 10})
	assert resp.status_code == 400
	data = resp.get_json()
	assert "error" in data
