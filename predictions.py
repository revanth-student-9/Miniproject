from flask import Blueprint, redirect, request, jsonify, session, current_app, render_template, url_for, flash
import pickle
import os
import pandas as pd
from datetime import datetime
from .models import Prediction, db
import numpy as np
import json
import tensorflow as tf
from keras.models import load_model
from werkzeug.utils import secure_filename
from tensorflow.keras.preprocessing import image



# Define the Blueprint
predictions_bp = Blueprint('predictions', __name__)

@predictions_bp.route('/test', methods=['GET'])
def test_prediction_route():
    return jsonify({'message': 'Predictions Blueprint is active!'}), 200

# Load Models
models_paths = os.path.join(os.getcwd(), 'models')
data_path = os.path.join(os.getcwd(), "data")       # For CSV + JSON

# Heart Disease Model
model_path = os.path.join(models_paths, 'resnet.h5')

class_indices_path = os.path.join(models_paths, "class_indices.json")
csv_info_path = os.path.join(data_path, "aircraft_detailed_info.csv")

# Load the trained model
model = load_model(model_path)

# Load class indices mapping
with open(class_indices_path, "r") as f:
    class_indices = json.load(f)
index_to_class = {v: k for k, v in class_indices.items()}

# Load aircraft metadata CSV (optional)
aircraft_info_df = pd.read_csv(csv_info_path)


def preprocess_and_predict(img_path):
    """Preprocess uploaded image and return top-5 predictions."""
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)

    preds = model.predict(img_array)[0]
    print("check:", preds)
    top_indices = preds.argsort()[-5:][::-1]
    print("check:", top_indices)

    top_predictions = []
    for idx in top_indices:
        print(idx)
        class_name = index_to_class[idx]
        print(class_name)
        confidence = float(preds[idx]) * 100
        print(confidence)
        top_predictions.append((class_name, confidence))

    best_prediction = top_predictions[0]
    print(best_prediction)
    print(top_predictions)
    return best_prediction, top_predictions


# Utility Functions



# Heart Disease Prediction Route
@predictions_bp.route('/predict/heart', methods=['GET', 'POST'])
def predict_aircraft():
    if request.method == 'GET':
        return render_template('predict_heart.html', result=None)

    if 'heartImage' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['heartImage']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    filename = secure_filename(file.filename)
    upload_folder = os.path.join(current_app.root_path, 'static', 'uploads')
    os.makedirs(upload_folder, exist_ok=True)
    file_path = os.path.join(upload_folder, filename)
    file.save(file_path)

    # Get predictions
    best_pred, top_preds = preprocess_and_predict(file_path)
    best_class, best_conf = best_pred
    print("best_class",best_class)
    print(aircraft_info_df.head())

    # Lookup aircraft metadata
    aircraft_row = aircraft_info_df[aircraft_info_df['Flight'] == best_class]
    print("aircraft_row",aircraft_row)
    metadata = aircraft_row.iloc[0].to_dict() if not aircraft_row.empty else {"Info": "No additional details found for this aircraft."}
    print("Final:",metadata)

    # Prepare result
    result = {
        "predicted_class": best_class,
        "confidence": round(best_conf, 2),
        "top_5": [{"class": c, "confidence": round(conf, 2)} for c, conf in top_preds],
        "metadata": metadata,
        "image_path": f"/static/uploads/{filename}"
    }

    return render_template('heart_result.html', result=result)


