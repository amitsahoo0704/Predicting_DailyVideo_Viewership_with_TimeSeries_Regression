# Unit tests for the model
import pickle
import numpy as np

from scripts.train_model import make_synthetic_data, train_and_save


def test_make_synthetic_data():
	df = make_synthetic_data(n=50)
	assert list(df.columns) == ["views_lag1", "views_lag7", "views_lag14", "views_mean7", "views"]
	assert len(df) == 50


def test_train_and_save_creates_predictive_model(tmp_path):
	model_path = tmp_path / "model" / "model.pkl"
	# train and save a model to the temporary path
	train_and_save(str(model_path))
	assert model_path.exists()
	with open(model_path, "rb") as f:
		model = pickle.load(f)

	X = np.array([[120, 100, 90, 103.3333], [80, 70, 65, 71.6667], [50, 40, 35, 41.6667]])
	preds = model.predict(X)
	assert len(preds) == 3
	# ensure predictions are numeric
	assert all(isinstance(float(p), float) for p in preds)
