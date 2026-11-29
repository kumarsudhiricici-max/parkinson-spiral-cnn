import os
import json
import joblib
import cv2
import numpy as np
from features import extract_features


def load(model_path):
    """Load a scikit-learn joblib model or a Keras CNN (.keras)."""
    if model_path.lower().endswith(".keras"):
        import tensorflow as tf
        return tf.keras.models.load_model(model_path)
    return joblib.load(model_path)


def predict(image,model,threshold=0.5):
    """Predict from an OpenCV image using a feature-based classifier."""
    if image is None:
        raise ValueError("Input image is empty.")
    features,_=extract_features(image)
    score=float(model.predict_proba(features.reshape(1,-1))[0,1])
    decision=int(score>=float(threshold))
    return decision,score,features


def predict_cnn(image,model,threshold=0.5):
    """Predict from an OpenCV image using the trained grayscale CNN."""
    if image is None:
        raise ValueError("Input image is empty.")
    if len(image.shape)==3:
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    else:
        gray=image.copy()
    gray=cv2.resize(gray,(128,128),interpolation=cv2.INTER_AREA)
    tensor=(gray.astype("float32")/255.0)[None,...,None]
    score=float(model.predict(tensor,verbose=0).reshape(-1)[0])
    decision=int(score>=float(threshold))
    return decision,score,None


def load_thresholds(metadata_path):
    """Read model-specific validation thresholds from models/metadata.json."""
    if not os.path.exists(metadata_path):
        return {}
    with open(metadata_path,"r",encoding="utf-8") as f:
        metadata=json.load(f)
    return metadata.get("thresholds",{})
