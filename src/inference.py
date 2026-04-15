import base64
from io import BytesIO

import numpy as np
from PIL import Image
from flask import Flask
import socketio
import eventlet
from tensorflow.keras.models import load_model

from data_preprocessing import preprocess_image

sio = socketio.Server()
app = Flask(__name__)

model = load_model("models/best_model.h5", safe_mode=False, compile=False)


def send_control(steering_angle, throttle):
    sio.emit(
        "steer",
        data={
            "steering_angle": str(steering_angle),
            "throttle": str(throttle),
        },
        skip_sid=True,
    )


@sio.on("telemetry")
def telemetry(sid, data):
    if data:
        image = Image.open(BytesIO(base64.b64decode(data["image"])))
        image = np.asarray(image)
        image = preprocess_image(image)
        image = np.expand_dims(image, axis=0)

        steering_angle = float(model.predict(image, verbose=0))
        throttle = 0.2

        print(f"Steering: {steering_angle:.4f}, Throttle: {throttle:.2f}")
        send_control(steering_angle, throttle)
    else:
        sio.emit("manual", data={}, skip_sid=True)


@sio.on("connect")
def connect(sid, environ):
    print("Connected to simulator")
    send_control(0, 0.2)


if __name__ == "__main__":
    app = socketio.Middleware(sio, app)
    eventlet.wsgi.server(eventlet.listen(("", 4567)), app)