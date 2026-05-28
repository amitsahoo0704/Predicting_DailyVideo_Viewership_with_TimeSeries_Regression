import requests

payload = {'views_lag1': 120, 'views_lag7': 100}
resp = requests.post('http://127.0.0.1:5000/predict', json=payload, timeout=5)
print('status', resp.status_code)
print(resp.json())
