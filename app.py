from flask import Flask, render_template, Response, jsonify
import cv2
import threading
import time

app = Flask(__name__)

LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

PREFERRED_CAMERA_INDEX = 0

face_cascade = cv2.CascadeClassifier("/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml")
smile_cascade = cv2.CascadeClassifier("/usr/share/opencv4/haarcascades/haarcascade_smile.xml")

if face_cascade.empty():
    raise RuntimeError("Impossible de charger haarcascade_frontalface_default.xml")

if smile_cascade.empty():
    raise RuntimeError("Impossible de charger haarcascade_smile.xml")

cap = cv2.VideoCapture(PREFERRED_CAMERA_INDEX, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError(
        f"Impossible d'ouvrir la webcam à l'index {PREFERRED_CAMERA_INDEX}"
    )

latest_emotion = "Waiting..."
latest_score = 0.0
latest_time = ""
latest_faces = 0
lock = threading.Lock()


def estimate_emotion(face_gray):
    smiles = smile_cascade.detectMultiScale(
        face_gray,
        scaleFactor=1.7,
        minNeighbors=20,
        minSize=(25, 25)
    )

    if len(smiles) > 0:
        return "Happy", 0.85, smiles

    h, w = face_gray.shape
    lower_half = face_gray[h // 2:h, :]
    _, thresh = cv2.threshold(lower_half, 70, 255, cv2.THRESH_BINARY_INV)

    total_pixels = lower_half.shape[0] * lower_half.shape[1]
    mouth_ratio = cv2.countNonZero(thresh) / float(total_pixels) if total_pixels else 0.0

    if mouth_ratio > 0.32:
        return "Surprise", 0.70, []

    return "Neutral", 0.60, []


def generate_frames():
    global latest_emotion, latest_score, latest_time, latest_faces

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            with lock:
                latest_emotion = "Camera error"
                latest_score = 0.0
                latest_time = time.strftime("%H:%M:%S")
                latest_faces = 0
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80)
        )

        emotion = "No face"
        score = 0.0
        face_count = len(faces)

        best_face = None
        best_area = 0

        for (x, y, w, h) in faces:
            area = w * h
            if area > best_area:
                best_area = area
                best_face = (x, y, w, h)

        if best_face is not None:
            x, y, w, h = best_face
            face_roi_gray = gray[y:y+h, x:x+w]

            emotion, score, smiles = estimate_emotion(face_roi_gray)

            if emotion == "Happy":
                color = (0, 255, 0)
            elif emotion == "Surprise":
                color = (0, 200, 255)
            else:
                color = (255, 255, 0)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            for (sx, sy, sw, sh) in smiles:
                cv2.rectangle(
                    frame[y:y+h, x:x+w],
                    (sx, sy),
                    (sx + sw, sy + sh),
                    (255, 0, 0),
                    2
                )

            cv2.putText(
                frame,
                f"{emotion} ({score:.2f})",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )
        else:
            cv2.putText(
                frame,
                "No face",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        with lock:
            latest_emotion = emotion
            latest_score = score
            latest_time = time.strftime("%H:%M:%S")
            latest_faces = face_count

        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/emotion")
def emotion():
    with lock:
        return jsonify({
            "emotion": latest_emotion,
            "score": round(latest_score, 4),
            "faces": latest_faces,
            "time": latest_time
        })


if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    finally:
        cap.release()
