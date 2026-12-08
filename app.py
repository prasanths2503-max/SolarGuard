
import os
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request
from PIL import Image

app = Flask(__name__)

MODEL_PATH = "SolarGuard_final_candidate.keras"
THRESHOLD = 0.4
IMAGE_SIZE = (160, 160)

# Load the trained SolarGuard V1 model
model = tf.keras.models.load_model(MODEL_PATH)

print("SolarGuard V1 model loaded successfully!")


def preprocess_image(image):
    image = image.convert("L")
    image = image.resize(IMAGE_SIZE)

    image = np.array(image).astype("float32")
    image = tf.convert_to_tensor(image)

    image = image[..., tf.newaxis]
    image = tf.image.grayscale_to_rgb(image)

    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)

    image = tf.expand_dims(image, axis=0)

    return image


@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    probability = None

    if request.method == "POST":

        if "image" not in request.files:
            return render_template("index.html",
                                   error="Please upload an image.")

        file = request.files["image"]

        if file.filename == "":
            return render_template("index.html",
                                   error="No image selected.")

        try:
            image = Image.open(file.stream).convert("L")

            processed_image = preprocess_image(image)

            probability = float(
                model.predict(processed_image, verbose=0)[0][0]
            )

            prediction = (
                "Defective" if probability >= THRESHOLD
                else "Healthy"
            )

        except Exception as e:
            return render_template("index.html", error=str(e))

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        threshold=THRESHOLD
    )


if __name__ == "__main__":
    app.run(debug=True)
