from flask import Flask, request, jsonify
import pickle
import pandas as pd
import os

app = Flask(__name__)

# Friendly-to-internal feature name mapping. Server accepts either form.
FRIENDLY_MAP = {
    'yesterday_views': 'views_lag1',
    'week_ago_views': 'views_lag7',
    'two_weeks_ago_views': 'views_lag14',
    'seven_day_avg_views': 'views_mean7'
}

model_path = os.path.join(os.path.dirname(__file__), 'model', 'model.pkl')
try:
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
except Exception:
    class DummyModel:
        def predict(self, X):
            return [0 for _ in range(len(X))]

    model = DummyModel()
    print(f"Warning: could not load model from {model_path}. Using DummyModel fallback.")

@app.route('/predict', methods=['POST'])
def predict():
    # basic input validation
    if not request.is_json:
        return jsonify({'error': 'Invalid content type, expected application/json'}), 400

    data = request.get_json()
    if not isinstance(data, dict):
        return jsonify({'error': 'Invalid payload, expected a JSON object'}), 400

    # accept friendly names by mapping them to internal keys; leave legacy keys as-is
    mapped = {}
    for k, v in data.items():
        if k in FRIENDLY_MAP:
            mapped[FRIENDLY_MAP[k]] = v
        else:
            mapped[k] = v

    required = ['views_lag1', 'views_lag7']
    missing = [k for k in required if k not in mapped]
    if missing:
        return jsonify({'error': f'Missing fields: {missing}'}), 400

    try:
        v1 = float(mapped['views_lag1'])
        v7 = float(mapped['views_lag7'])
    except Exception:
        return jsonify({'error': 'views_lag1 and views_lag7 must be numbers'}), 400

    # optional enhanced features (accept friendly names too via mapping)
    v14 = mapped.get('views_lag14')
    mean7 = mapped.get('views_mean7')
    try:
        v14 = float(v14) if v14 is not None else None
    except Exception:
        return jsonify({'error': 'views_lag14 must be a number if provided'}), 400
    try:
        mean7 = float(mean7) if mean7 is not None else None
    except Exception:
        return jsonify({'error': 'views_mean7 must be a number if provided'}), 400

    # sensible fallbacks if extended features are missing
    if v14 is None:
        v14 = v7
    if mean7 is None:
        mean7 = (v1 + v7 + v14) / 3.0

    df = pd.DataFrame([{'views_lag1': v1, 'views_lag7': v7, 'views_lag14': v14, 'views_mean7': mean7}])
    prediction = model.predict(df)[0]
    return jsonify({'prediction': float(prediction)})


@app.route('/', methods=['GET'])
def index():
    # return exact plain-text block so the webpage shows only this content
    text = '{\n  "service": "Video view predictor",\n  "status": "ok",\n  "usage": "POST /predict with JSON {\\"yesterday_views\\": <int>, \\\"week_ago_views\\": <int>}"\n}'
    return app.response_class(response=text, status=200, mimetype='text/plain')


@app.route('/dashboard', methods=['GET'])
def dashboard():
        # dashboard HTML uses friendly names (yesterday_views, week_ago_views, ...)
        html = '''
<!doctype html>
<html>
    <head>
        <meta charset="utf-8">
        <title>Video View Predictor Dashboard</title>
        <meta name="robots" content="noindex">
    </head>
    <body>
        <h1>Video View Predictor</h1>
        <!-- version: friendly-names-v2 -->
        <form id="predict-form">
            <label>Yesterday views: <input type="number" name="yesterday_views" value="120"/></label><br/>
            <label>Week-ago views: <input type="number" name="week_ago_views" value="100"/></label><br/>
            <label>Two-weeks-ago views: <input type="number" name="two_weeks_ago_views"/></label><br/>
            <label>7-day average views: <input type="number" step="any" name="seven_day_avg_views"/></label><br/>
            <button type="submit">Predict</button>
        </form>
        <pre id="output"></pre>
        <script>
            const form = document.getElementById('predict-form');
            const out = document.getElementById('output');
            form.addEventListener('submit', async (e) => {
                e.preventDefault();
                const data = {};
                new FormData(form).forEach((v,k) => { if (v !== '') data[k] = Number(v); });
                out.textContent = 'Requesting...';
                try {
                    const resp = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
                    const j = await resp.json();
                    out.textContent = JSON.stringify(j, null, 2);
                } catch(err) {
                    out.textContent = 'Error: ' + err;
                }
            });
        </script>
    </body>
</html>
'''
        return app.response_class(response=html, status=200, mimetype='text/html')

if __name__ == '__main__':
    app.run(debug=True)
