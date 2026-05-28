# AAVAIL Capstone Project

This project predicts daily video views for a streaming platform using time-series regression.

## Features
- Time-series modeling of daily views
- Flask API for predictions
- Small demo dashboard for manual testing
- Unit tests for API and model

## How to Run (local)

1. Clone the repo
2. Create and activate a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install requirements:

```powershell
pip install -r Predicting-Daily-Video-Viewership-with-Time-Series-Regression-main/requirements.txt
```

4. (Optional) Retrain model to get a fresh `model/model.pkl`:

```powershell
python Predicting-Daily-Video-Viewership-with-Time-Series-Regression-main/scripts/train_model.py
```

5. Start the Flask app:

```powershell
python Predicting-Daily-Video-Viewership-with-Time-Series-Regression-main/app.py
```

6. Open the dashboard in your browser:

```
http://127.0.0.1:5000/dashboard
```

## API Usage

- POST `/predict` — returns a numeric prediction. The server accepts either the legacy internal keys or friendly keys (recommended):

Friendly keys (preferred):

- `yesterday_views` — previous day's views (equivalent to `views_lag1`)
- `week_ago_views` — views 7 days ago (equivalent to `views_lag7`)
- `two_weeks_ago_views` — views 14 days ago (equivalent to `views_lag14`) — optional
- `seven_day_avg_views` — 7-day rolling mean — optional

Example curl (minimal):

```powershell
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d "{\"yesterday_views\":120,\"week_ago_views\":100}"
```

Example Python:

```python
import requests
resp = requests.post('http://127.0.0.1:5000/predict', json={'yesterday_views':120,'week_ago_views':100})
print(resp.json())
```

## Dashboard

Visit `/dashboard` to open a tiny UI for entering inputs and getting immediate predictions. The dashboard accepts the friendly names above and will compute sensible fallbacks if optional fields are omitted.

## Tests

Run unit tests (from the inner project folder):

```powershell
# from the inner project directory
python -m pytest -q
```

## Notes
- The API validates input types and returns `400` with an error message for invalid payloads.
- The model is a simple RandomForest trained on synthetic features in `scripts/train_model.py` for demo purposes.

