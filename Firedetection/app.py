import os
import uuid
import cv2
import numpy as np
import base64
from io import BytesIO
from flask import Flask, render_template, request, send_file, Response, url_for, jsonify
from ultralytics import YOLO
from hybrid_model import HybridClassifier
from gradcam import overlay_heatmap

# ── DISABLE GPU ───────────────────────────────────────────────────────────
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Disable GPU globally

# ── CONFIG ────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
MODEL_PATH = os.path.join(BASE_DIR, 'weights', 'best.pt')

# ── CLASS OVERRIDE ────────────────────────────────────────────────────────
CLASS_MAP = {
    0: 'Smoke',
    1: 'Fire'
}

COLORS = {
    'Fire': (0, 0, 255),
    'Smoke': (0, 255, 255)
}

# ── APP SETUP ─────────────────────────────────────────────────────────────
app = Flask(__name__)
# Global variable to track current detections for the video stream
current_stream_detections = []

@app.route('/get_detections')
def get_detections():
    return jsonify({"detections": current_stream_detections})

model = YOLO(MODEL_PATH)
model.to('cpu')

hybrid_clf = HybridClassifier()

# ── HOME ──────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

# ── IMAGE PROCESSING ──────────────────────────────────────────────────────
@app.route('/upload_image', methods=['POST'])
def upload_image():
    try:
        file = request.files.get('file')
        if not file:
            return jsonify({"error": "No file uploaded"}), 400

        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({"error": "Image decode failed"}), 400

        results = model(img)[0]
        detections_found = False
        detection_list = []

        for det in results.boxes:
            detections_found = True
            cls_id = int(det.cls[0])
            cls_name = CLASS_MAP.get(cls_id, f"Class {cls_id}")
            x1, y1, x2, y2 = map(int, det.xyxy[0])
            conf = float(det.conf[0])
            color = COLORS.get(cls_name, (255, 255, 255))
            
            detection_list.append({
                "class": cls_name,
                "percentage": int(conf * 100)
            })

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            # Format confidence as percentage
            text = f"{cls_name} {conf * 100:.0f}%"
            font_scale = 0.8
            thickness = 2
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
            label_x = x1
            label_y = y2 + text_size[1] + 10
            cv2.putText(img, text, (label_x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
        
        if not detections_found:
            cv2.putText(img, "No Fire or Smoke Detected", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        # --- HYBRID CLASSIFICATION & GRAD-CAM ---
        label, conf_score = hybrid_clf.predict(img)
        heatmap = hybrid_clf.get_gradcam_heatmap(img)
        img_with_heatmap = overlay_heatmap(img, heatmap)

        # Draw hybrid info on the image as well
        h_text = f"Hybrid: {label} ({conf_score*100:.1f}%)"
        cv2.putText(img_with_heatmap, h_text, (20, img.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        _, buf = cv2.imencode('.png', img_with_heatmap)
        img_base64 = base64.b64encode(buf).decode('utf-8')
        
        return jsonify({
            "image": img_base64,
            "prediction": label,
            "confidence": int(conf_score * 100),
            "detections": detection_list
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/upload_video', methods=['POST'])
def upload_video():
    file = request.files['file']
    if not file:
        return jsonify({"error": "No file uploaded"}), 400

    save_path = os.path.join(UPLOAD_DIR, 'live_input.mp4')
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    file.save(save_path)

    app.config['CURRENT_VIDEO_PATH'] = save_path
    return jsonify({"stream_url": "/video_feed"})

# ── VIDEO PROCESSING FUNCTION ─────────────────────────────────────────────
def gen_frames(input_path, output_path):
    cap = cv2.VideoCapture(input_path)

    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret or frame is None:
            break

        results = model(frame)[0]
        detections_found = False
        new_detections = []
        for det in results.boxes:
            detections_found = True
            cls_id = int(det.cls[0])
            cls_name = CLASS_MAP.get(cls_id, f"Class {cls_id}")
            x1, y1, x2, y2 = map(int, det.xyxy[0])
            conf = float(det.conf[0])
            color = COLORS.get(cls_name, (255, 255, 255))
            new_detections.append({"class": cls_name, "percentage": int(conf * 100)})

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text = f"{cls_name} {conf*100:.0f}%"
            font_scale = 0.8
            thickness = 2
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
            label_x = x1
            label_y = y2 + text_size[1] + 10
            cv2.putText(frame, text, (label_x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

        global current_stream_detections
        current_stream_detections = new_detections

        if not detections_found:
            cv2.putText(frame, "Monitoring: No Fire/Smoke", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        out_writer.write(frame)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()
    out_writer.release()

def gen_live_frames(video_path):
    cap = cv2.VideoCapture(video_path)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        results = model(frame)[0]
        detections_found = False
        new_detections = []
        for det in results.boxes:
            detections_found = True
            cls_id = int(det.cls[0])
            cls_name = CLASS_MAP.get(cls_id, f"Class {cls_id}")
            x1, y1, x2, y2 = map(int, det.xyxy[0])
            conf = float(det.conf[0])
            color = COLORS.get(cls_name, (255, 255, 255))
            new_detections.append({"class": cls_name, "percentage": int(conf * 100)})

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text = f"{cls_name} {conf*100:.0f}%"
            font_scale = 0.8
            thickness = 2
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
            label_x = x1
            label_y = y2 + text_size[1] + 10
            cv2.putText(frame, text, (label_x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

        global current_stream_detections
        current_stream_detections = new_detections

        if not detections_found:
            cv2.putText(frame, "Monitoring: No Fire/Smoke", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

@app.route('/video_feed')
def video_feed():
    video_path = app.config.get('CURRENT_VIDEO_PATH')
    return Response(gen_live_frames(video_path),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

def run_app():
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=False)

if __name__ == "__main__":
    run_app()
