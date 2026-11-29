"""Inference helpers for feature-based models and the CNN."""
import os
import joblib
import cv2
import numpy as np

from features import extract_features


def load(model_path):
    """Load a scikit-learn joblib model or a Keras .keras model."""
    if str(model_path).lower().endswith(".keras"):
        import tensorflow as tf
        return tf.keras.models.load_model(model_path)
    return joblib.load(model_path)


def predict(image, model, model_type=None, threshold=0.5):
    """Return (class_prediction, Parkinson score, handcrafted_features).

    CNN models accept a Keras model and use a 128x128 grayscale image.
    Feature models accept a fitted scikit-learn estimator/pipeline.
    """
    features, _ = extract_features(image)
    is_cnn = model_type == "cnn" or (
        model_type is None and model.__class__.__module__.startswith("keras")
    )

    if is_cnn:
        gray = image
        if gray is None:
            raise ValueError("Empty image")
        if len(gray.shape) == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
        batch = (gray.astype("float32") / 255.0)[np.newaxis, ..., np.newaxis]
        score = float(model.predict(batch, verbose=0).reshape(-1)[0])
    else:
        score = float(model.predict_proba(features.reshape(1, -1))[0, 1])

    prediction = int(score >= float(threshold))
    return prediction, score, features
