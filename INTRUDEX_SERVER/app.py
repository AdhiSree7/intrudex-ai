from flask import Flask, jsonify
from ultralytics import YOLO
import cv2
import datetime

app = Flask(__name__)

model = YOLO("yolov8n.pt")

current_animal="None"

animals=["tiger","lion","elephant","person","pig","peacock"]

def detect():

    global current_animal

    cap=cv2.VideoCapture(0)

    while True:

        ret,frame=cap.read()

        results=model(frame)

        for r in results:

            for box in r.boxes:

                cls=int(box.cls[0])
                name=model.names[cls]

                if name in animals:

                    current_animal=name

@app.route("/animal")

def animal():

    return jsonify({

    "animal":current_animal,
    "time":str(datetime.datetime.now())

    })


if __name__=="__main__":

    app.run(host="0.0.0.0",port=10000)
