from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image
import torch
import os
from model import model, transform  # your model.py should define model & transform

# Flask app
app = Flask(__name__)
CORS(app)  # Allow cross-origin requests

# Folder to temporarily save uploaded images
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()  # Set model to evaluation mode

# Serve the frontend
@app.route("/")
def index():
    return render_template("deep.html")  # deep.html should be inside 'templates' folder

# Image prediction API
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    try:
        # Process image
        image = Image.open(filepath).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)

        # Prediction
        with torch.no_grad():
            outputs = model(image)
            _, predicted = outputs.max(1)
            label = "AI-generated Image" if predicted.item() == 0 else "Real Image"


        return jsonify({"result": label})

    except Exception as e:
        print("Error processing image:", e)
        return jsonify({"error": "Failed to process image"}), 500

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
