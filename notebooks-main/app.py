from flask import Flask, render_template, request
import os, cv2, numpy as np
from ultralytics import YOLO

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Tunables (balanced)
CONF_THRESHOLD = 0.60   # confidence to accept a box
NMS_THRESHOLD  = 0.60   # less aggressive suppression (keeps adjacent people)
MIN_AREA       = 800    # allow smaller people

# Use a slightly larger, more accurate model
model = YOLO("yolov8s.pt")  # downloads automatically

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("image")
        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            # Run inference at a bit higher resolution for tighter boxes
            results = model.predict(filepath, conf=CONF_THRESHOLD, iou=0.5, imgsz=960)

            img = cv2.imread(filepath)
            boxes, scores = [], []

            for r in results:
                for b in r.boxes:
                    if model.names[int(b.cls[0])] != "person":
                        continue
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    if (x2 - x1) * (y2 - y1) < MIN_AREA:
                        continue
                    boxes.append([x1, y1, x2 - x1, y2 - y1])  # x,y,w,h
                    scores.append(float(b.conf[0]))

            indices = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESHOLD, NMS_THRESHOLD)
            person_count = 0
            if len(indices) > 0:
                for i in indices.flatten().tolist():
                    x, y, w, h = boxes[i]
                    person_count += 1
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(img, f"Person {scores[i]:.2f}", (x, max(y - 6, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            result_path = os.path.join(RESULT_FOLDER, "result.jpg")
            cv2.imwrite(result_path, img)
            return render_template("result.html", count=person_count, result_image=result_path)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
