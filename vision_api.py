"""
Project 2: Computer Vision API v10.0
======================================
Advanced object detection with:
  - ModelManager: Lazy-load detection, segmentation, classification, pose models
  - Video processing: Analyze every Nth frame with summary
  - Claude Vision: Natural language descriptions combining YOLO + Claude
  - Image comparison: Jaccard similarity of detected objects
  - WebSocket real-time detection for webcam streams
  - Result cache (LRU by image hash + model + confidence)
  - Detection history with export (JSON/CSV)
  - Full tabbed web UI (Upload/Camera/Video/Compare/History)

Deployed as FastAPI on port 8001.
"""

from __future__ import annotations

import io
import os
import base64
import hashlib
import json
import time
import uuid
import tempfile
from collections import OrderedDict
from typing import Optional

import anthropic
from fastapi import FastAPI, UploadFile, File, Query, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# --- App Setup ---
app = FastAPI(
    title="Computer Vision API",
    description="Multi-model object detection with video, Claude Vision, WebSocket, and web UI",
    version="10.0.0",
)

claude = anthropic.Anthropic()


# --- Model Manager ---
class ModelManager:
    """Lazy-load YOLO models on demand."""
    AVAILABLE = {
        "yolov8n": {"path": "yolov8n.pt", "type": "detection", "desc": "Nano - fastest, least accurate"},
        "yolov8s": {"path": "yolov8s.pt", "type": "detection", "desc": "Small - good balance"},
        "yolov8m": {"path": "yolov8m.pt", "type": "detection", "desc": "Medium - more accurate"},
        "yolov8n-seg": {"path": "yolov8n-seg.pt", "type": "segmentation", "desc": "Nano segmentation"},
        "yolov8n-pose": {"path": "yolov8n-pose.pt", "type": "pose", "desc": "Nano pose estimation"},
        "yolov8n-cls": {"path": "yolov8n-cls.pt", "type": "classification", "desc": "Nano classification"},
    }

    def __init__(self):
        self._models: dict[str, YOLO] = {}
        # Pre-load the default model
        self.get("yolov8n")

    def get(self, name: str) -> YOLO:
        if name not in self.AVAILABLE:
            raise ValueError(f"Unknown model: {name}. Available: {list(self.AVAILABLE.keys())}")
        if name not in self._models:
            self._models[name] = YOLO(self.AVAILABLE[name]["path"])
        return self._models[name]

    def list_models(self) -> list[dict]:
        return [
            {"name": k, "loaded": k in self._models, **v}
            for k, v in self.AVAILABLE.items()
        ]


models = ModelManager()


# --- Cache ---
class LRUCache:
    def __init__(self, maxsize: int = 200):
        self._cache: OrderedDict = OrderedDict()
        self._maxsize = maxsize
        self.hits = 0
        self.misses = 0

    def _key(self, img_hash: str, model: str, conf: float) -> str:
        return f"{img_hash}:{model}:{conf}"

    def get(self, img_hash: str, model: str, conf: float):
        k = self._key(img_hash, model, conf)
        if k in self._cache:
            self._cache.move_to_end(k)
            self.hits += 1
            return self._cache[k]
        self.misses += 1
        return None

    def put(self, img_hash: str, model: str, conf: float, value):
        k = self._key(img_hash, model, conf)
        self._cache[k] = value
        self._cache.move_to_end(k)
        if len(self._cache) > self._maxsize:
            self._cache.popitem(last=False)


cache = LRUCache(maxsize=200)

# --- History ---
history: list[dict] = []


def add_to_history(request_id: str, model_name: str, detections: list, image_size: dict,
                   process_time_ms: float, thumbnail_b64: Optional[str] = None):
    history.append({
        "request_id": request_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_name,
        "total_objects": len(detections),
        "detections": detections,
        "image_size": image_size,
        "process_time_ms": round(process_time_ms, 1),
        "thumbnail_b64": thumbnail_b64,
    })
    # Keep last 500
    if len(history) > 500:
        history.pop(0)


def image_hash(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def make_thumbnail(image: Image.Image, size: int = 120) -> str:
    thumb = image.copy()
    thumb.thumbnail((size, size))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=60)
    return base64.b64encode(buf.getvalue()).decode()


def run_detection(image: Image.Image, model_name: str = "yolov8n",
                  confidence: float = 0.25, nms: float = 0.45) -> tuple[list[dict], float]:
    """Run YOLO detection and return (detections, process_time_ms)."""
    model = models.get(model_name)
    start = time.time()
    results = model(image, conf=confidence, iou=nms, verbose=False)
    elapsed = (time.time() - start) * 1000
    result = results[0]

    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]

        detections.append({
            "class_name": cls_name,
            "confidence": round(conf, 4),
            "bbox": {"x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1)},
            "area": round((x2 - x1) * (y2 - y1), 1),
        })

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections, elapsed


def get_annotated_b64(image: Image.Image, model_name: str = "yolov8n",
                      confidence: float = 0.25, nms: float = 0.45) -> str:
    model = models.get(model_name)
    results = model(image, conf=confidence, iou=nms, verbose=False)
    annotated = results[0].plot()
    img = Image.fromarray(annotated)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


# --- Web UI ---
@app.get("/", response_class=HTMLResponse)
def home():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Vision API v10</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: #0a0a0f;
            color: #e1e1e6;
            min-height: 100vh;
        }
        header {
            background: #12121a;
            padding: 16px 24px;
            border-bottom: 1px solid #1e1e2e;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        header h1 { font-size: 20px; color: #8b5cf6; }
        .tabs {
            display: flex;
            gap: 4px;
            background: #1a1a2e;
            padding: 4px;
            border-radius: 10px;
        }
        .tab {
            padding: 8px 18px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 13px;
            color: #888;
            border: none;
            background: none;
        }
        .tab.active { background: #8b5cf6; color: #fff; }
        .tab:hover:not(.active) { color: #ccc; }

        .content { max-width: 1000px; margin: 24px auto; padding: 0 24px; }
        .panel { display: none; }
        .panel.active { display: block; }

        .controls {
            display: flex;
            gap: 16px;
            margin-bottom: 16px;
            flex-wrap: wrap;
            align-items: center;
        }
        .control-group { display: flex; flex-direction: column; gap: 4px; }
        .control-group label { font-size: 11px; color: #888; }
        select, input[type="range"] {
            padding: 8px 10px;
            background: #1a1a2e;
            border: 1px solid #2a2a3e;
            border-radius: 6px;
            color: #e1e1e6;
            font-size: 13px;
        }
        .range-val { font-size: 12px; color: #8b5cf6; }

        .drop-zone {
            border: 2px dashed #2a2a3e;
            border-radius: 12px;
            padding: 48px;
            text-align: center;
            cursor: pointer;
            transition: all 0.2s;
            margin-bottom: 16px;
        }
        .drop-zone:hover, .drop-zone.dragover { border-color: #8b5cf6; background: rgba(139,92,246,0.05); }
        .drop-zone input { display: none; }

        .results {
            background: #12121a;
            border-radius: 12px;
            padding: 16px;
            margin-top: 16px;
        }
        .result-img { max-width: 100%; border-radius: 8px; margin-bottom: 12px; }
        .det-list { display: flex; flex-wrap: wrap; gap: 8px; }
        .det-chip {
            background: #1a1a2e;
            padding: 6px 12px;
            border-radius: 16px;
            font-size: 13px;
        }
        .det-chip .conf { color: #8b5cf6; margin-left: 4px; }
        .process-time { font-size: 12px; color: #666; margin-top: 8px; }

        .history-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
            gap: 12px;
        }
        .history-card {
            background: #12121a;
            border-radius: 10px;
            padding: 12px;
        }
        .history-card img { width: 100%; border-radius: 6px; margin-bottom: 8px; }
        .history-meta { font-size: 12px; color: #888; }

        .camera-container { text-align: center; }
        .camera-container video, .camera-container canvas {
            max-width: 100%;
            border-radius: 12px;
            background: #12121a;
        }
        .cam-controls { margin: 12px 0; display: flex; gap: 10px; justify-content: center; }
        .btn {
            padding: 10px 20px;
            border: none;
            border-radius: 8px;
            font-size: 14px;
            cursor: pointer;
            color: #fff;
        }
        .btn-primary { background: #8b5cf6; }
        .btn-primary:hover { background: #7c4ae0; }
        .btn-danger { background: #e74c3c; }
        .btn-secondary { background: #2a2a3e; }
        .btn:disabled { opacity: 0.5; cursor: not-allowed; }
        .status { color: #888; font-size: 13px; margin-top: 8px; }

        .compare-row { display: flex; gap: 16px; }
        .compare-col { flex: 1; }
        .compare-results { margin-top: 16px; }
        .similarity-bar {
            height: 24px;
            background: #1a1a2e;
            border-radius: 12px;
            overflow: hidden;
            margin: 8px 0;
        }
        .similarity-fill { height: 100%; background: #8b5cf6; border-radius: 12px; transition: width 0.3s; }

        .export-btns { margin-bottom: 16px; display: flex; gap: 8px; }
    </style>
</head>
<body>
    <header>
        <h1>Vision API v10</h1>
        <div class="tabs">
            <button class="tab active" onclick="switchPanel('upload')">Upload</button>
            <button class="tab" onclick="switchPanel('camera')">Camera</button>
            <button class="tab" onclick="switchPanel('video')">Video</button>
            <button class="tab" onclick="switchPanel('compare')">Compare</button>
            <button class="tab" onclick="switchPanel('history')">History</button>
        </div>
    </header>

    <div class="content">
        <!-- Controls -->
        <div class="controls">
            <div class="control-group">
                <label>Model</label>
                <select id="modelSelect">
                    <option value="yolov8n">YOLOv8n (Nano)</option>
                    <option value="yolov8s">YOLOv8s (Small)</option>
                    <option value="yolov8m">YOLOv8m (Medium)</option>
                    <option value="yolov8n-seg">Segmentation</option>
                    <option value="yolov8n-pose">Pose</option>
                    <option value="yolov8n-cls">Classification</option>
                </select>
            </div>
            <div class="control-group">
                <label>Confidence <span class="range-val" id="confVal">0.25</span></label>
                <input type="range" id="confSlider" min="0.05" max="0.95" step="0.05" value="0.25"
                       oninput="document.getElementById('confVal').textContent=this.value">
            </div>
            <div class="control-group">
                <label>NMS <span class="range-val" id="nmsVal">0.45</span></label>
                <input type="range" id="nmsSlider" min="0.1" max="0.9" step="0.05" value="0.45"
                       oninput="document.getElementById('nmsVal').textContent=this.value">
            </div>
        </div>

        <!-- Upload Panel -->
        <div class="panel active" id="panel-upload">
            <div class="drop-zone" id="dropZone" onclick="document.getElementById('fileInput').click()">
                <div style="font-size:32px;margin-bottom:8px">📷</div>
                Drop an image here or click to upload
                <input type="file" id="fileInput" accept="image/*">
            </div>
            <div class="results" id="uploadResults" style="display:none"></div>
        </div>

        <!-- Camera Panel -->
        <div class="panel" id="panel-camera">
            <div class="camera-container">
                <video id="camVideo" autoplay playsinline style="display:none;max-height:500px"></video>
                <canvas id="camCanvas" style="max-height:500px"></canvas>
                <div class="cam-controls">
                    <button class="btn btn-primary" id="camStartBtn" onclick="startCamera()">Start Camera</button>
                    <button class="btn btn-danger" id="camStopBtn" onclick="stopCamera()" disabled>Stop</button>
                </div>
                <div class="det-list" id="camDetections"></div>
                <div class="status" id="camStatus"></div>
            </div>
        </div>

        <!-- Video Panel -->
        <div class="panel" id="panel-video">
            <div class="drop-zone" onclick="document.getElementById('videoInput').click()">
                <div style="font-size:32px;margin-bottom:8px">🎬</div>
                Drop a video or click to upload
                <input type="file" id="videoInput" accept="video/*" style="display:none">
            </div>
            <div class="results" id="videoResults" style="display:none"></div>
        </div>

        <!-- Compare Panel -->
        <div class="panel" id="panel-compare">
            <div class="compare-row">
                <div class="compare-col">
                    <div class="drop-zone" onclick="document.getElementById('cmpInput1').click()">
                        Image 1
                        <input type="file" id="cmpInput1" accept="image/*" style="display:none">
                    </div>
                    <div id="cmpPreview1"></div>
                </div>
                <div class="compare-col">
                    <div class="drop-zone" onclick="document.getElementById('cmpInput2').click()">
                        Image 2
                        <input type="file" id="cmpInput2" accept="image/*" style="display:none">
                    </div>
                    <div id="cmpPreview2"></div>
                </div>
            </div>
            <button class="btn btn-primary" onclick="compareImages()" style="margin-top:12px">Compare</button>
            <div class="compare-results" id="compareResults"></div>
        </div>

        <!-- History Panel -->
        <div class="panel" id="panel-history">
            <div class="export-btns">
                <button class="btn btn-secondary" onclick="exportHistory('json')">Export JSON</button>
                <button class="btn btn-secondary" onclick="exportHistory('csv')">Export CSV</button>
                <button class="btn btn-secondary" onclick="loadHistory()">Refresh</button>
            </div>
            <div class="history-grid" id="historyGrid"></div>
        </div>
    </div>

    <script>
    function switchPanel(name) {
        document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
        document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
        document.getElementById('panel-' + name).classList.add('active');
        event.target.classList.add('active');
        if (name === 'history') loadHistory();
    }

    function getParams() {
        return {
            model: document.getElementById('modelSelect').value,
            confidence: document.getElementById('confSlider').value,
            nms: document.getElementById('nmsSlider').value
        };
    }

    // --- Upload ---
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');

    dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('dragover'); });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', e => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) detectImage(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener('change', () => { if (fileInput.files.length) detectImage(fileInput.files[0]); });

    async function detectImage(file) {
        const p = getParams();
        const form = new FormData();
        form.append('file', file);
        const url = `/detect?model=${p.model}&confidence=${p.confidence}&nms=${p.nms}&return_image=true`;
        const res = await fetch(url, {method: 'POST', body: form});
        const data = await res.json();
        const div = document.getElementById('uploadResults');
        div.style.display = 'block';
        let html = '';
        if (data.annotated_image_base64) {
            html += `<img class="result-img" src="data:image/jpeg;base64,${data.annotated_image_base64}">`;
        }
        html += `<div style="margin-bottom:8px"><strong>${data.total_objects} objects</strong> (${data.process_time_ms}ms)</div>`;
        html += '<div class="det-list">';
        data.detections.forEach(d => {
            html += `<span class="det-chip">${d.class_name}<span class="conf">${(d.confidence*100).toFixed(1)}%</span></span>`;
        });
        html += '</div>';
        if (data.request_id) html += `<div class="process-time">ID: ${data.request_id}</div>`;
        div.innerHTML = html;
    }

    // --- Camera ---
    let camStream = null;
    let camWs = null;
    let camRunning = false;

    async function startCamera() {
        try {
            camStream = await navigator.mediaDevices.getUserMedia({video: {width: 640, height: 480}});
            const video = document.getElementById('camVideo');
            video.srcObject = camStream;
            video.style.display = 'block';
            document.getElementById('camStartBtn').disabled = true;
            document.getElementById('camStopBtn').disabled = false;
            camRunning = true;

            const canvas = document.getElementById('camCanvas');
            const ctx = canvas.getContext('2d');

            // WebSocket detection loop
            const p = getParams();
            const wsUrl = `ws://${location.host}/ws/detect?model=${p.model}&confidence=${p.confidence}&nms=${p.nms}`;
            camWs = new WebSocket(wsUrl);

            camWs.onmessage = (event) => {
                const data = JSON.parse(event.data);
                if (data.annotated_b64) {
                    const img = new window.Image();
                    img.onload = () => {
                        canvas.width = img.width;
                        canvas.height = img.height;
                        ctx.drawImage(img, 0, 0);
                    };
                    img.src = 'data:image/jpeg;base64,' + data.annotated_b64;
                }
                const dets = document.getElementById('camDetections');
                dets.innerHTML = (data.detections || []).map(d =>
                    `<span class="det-chip">${d.class_name}<span class="conf">${(d.confidence*100).toFixed(1)}%</span></span>`
                ).join('');
                document.getElementById('camStatus').textContent = `${data.fps || 0} FPS | ${data.total_objects || 0} objects`;
            };

            camWs.onopen = () => { sendCamFrame(); };

            function sendCamFrame() {
                if (!camRunning || camWs.readyState !== 1) return;
                const tmpCanvas = document.createElement('canvas');
                tmpCanvas.width = video.videoWidth || 640;
                tmpCanvas.height = video.videoHeight || 480;
                tmpCanvas.getContext('2d').drawImage(video, 0, 0);
                const dataUrl = tmpCanvas.toDataURL('image/jpeg', 0.7);
                const b64 = dataUrl.split(',')[1];
                camWs.send(b64);
                setTimeout(sendCamFrame, 200); // ~5fps
            }
        } catch(e) {
            document.getElementById('camStatus').textContent = 'Camera access denied: ' + e.message;
        }
    }

    function stopCamera() {
        camRunning = false;
        if (camWs) camWs.close();
        if (camStream) camStream.getTracks().forEach(t => t.stop());
        document.getElementById('camVideo').style.display = 'none';
        document.getElementById('camStartBtn').disabled = false;
        document.getElementById('camStopBtn').disabled = true;
        document.getElementById('camStatus').textContent = 'Stopped';
    }

    // --- Video ---
    document.getElementById('videoInput').addEventListener('change', async function() {
        if (!this.files.length) return;
        const form = new FormData();
        form.append('file', this.files[0]);
        const p = getParams();
        const div = document.getElementById('videoResults');
        div.style.display = 'block';
        div.innerHTML = '<div style="color:#888">Processing video... this may take a moment.</div>';
        const res = await fetch(`/detect/video?model=${p.model}&confidence=${p.confidence}&frame_interval=30`, {method: 'POST', body: form});
        const data = await res.json();
        let html = `<div><strong>${data.total_frames_analyzed} frames analyzed</strong> (${data.process_time_ms}ms total)</div>`;
        html += `<div style="margin:8px 0">Objects found: ${JSON.stringify(data.summary.object_counts)}</div>`;
        html += '<div class="det-list">';
        Object.entries(data.summary.object_counts).forEach(([cls, count]) => {
            html += `<span class="det-chip">${cls}<span class="conf">x${count}</span></span>`;
        });
        html += '</div>';
        div.innerHTML = html;
    });

    // --- Compare ---
    let cmpFiles = [null, null];
    document.getElementById('cmpInput1').addEventListener('change', function() {
        cmpFiles[0] = this.files[0];
        showPreview(this.files[0], 'cmpPreview1');
    });
    document.getElementById('cmpInput2').addEventListener('change', function() {
        cmpFiles[1] = this.files[0];
        showPreview(this.files[0], 'cmpPreview2');
    });

    function showPreview(file, targetId) {
        const reader = new FileReader();
        reader.onload = e => {
            document.getElementById(targetId).innerHTML = `<img src="${e.target.result}" style="max-width:100%;border-radius:8px">`;
        };
        reader.readAsDataURL(file);
    }

    async function compareImages() {
        if (!cmpFiles[0] || !cmpFiles[1]) { alert('Please select two images'); return; }
        const form = new FormData();
        form.append('file1', cmpFiles[0]);
        form.append('file2', cmpFiles[1]);
        const p = getParams();
        const res = await fetch(`/compare?model=${p.model}&confidence=${p.confidence}`, {method: 'POST', body: form});
        const data = await res.json();
        const div = document.getElementById('compareResults');
        div.innerHTML = `
            <h3 style="margin:12px 0">Similarity: ${(data.similarity*100).toFixed(1)}%</h3>
            <div class="similarity-bar"><div class="similarity-fill" style="width:${data.similarity*100}%"></div></div>
            <div style="font-size:13px;margin-top:8px">
                <div>Shared objects: ${data.shared_objects.join(', ') || 'none'}</div>
                <div>Image 1 only: ${data.image1_only.join(', ') || 'none'}</div>
                <div>Image 2 only: ${data.image2_only.join(', ') || 'none'}</div>
            </div>`;
    }

    // --- History ---
    async function loadHistory() {
        const res = await fetch('/history');
        const data = await res.json();
        const grid = document.getElementById('historyGrid');
        grid.innerHTML = data.entries.slice(-50).reverse().map(h => `
            <div class="history-card">
                ${h.thumbnail_b64 ? `<img src="data:image/jpeg;base64,${h.thumbnail_b64}">` : ''}
                <div><strong>${h.total_objects} objects</strong> | ${h.model}</div>
                <div class="history-meta">${h.timestamp} | ${h.process_time_ms}ms</div>
                <div class="det-list" style="margin-top:6px">
                    ${h.detections.slice(0,5).map(d => `<span class="det-chip" style="font-size:11px">${d.class_name}</span>`).join('')}
                </div>
            </div>
        `).join('');
    }

    async function exportHistory(fmt) {
        const res = await fetch(`/export?format=${fmt}`);
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `detections.${fmt}`;
        a.click();
    }
    </script>
</body>
</html>
"""


# --- Detection Endpoints ---
@app.post("/detect")
async def detect_objects(
    file: UploadFile = File(...),
    model: str = Query("yolov8n", description="Model name"),
    confidence: float = Query(0.25, ge=0.05, le=0.95),
    nms: float = Query(0.45, ge=0.1, le=0.9),
    return_image: bool = Query(False),
):
    """Detect objects in an uploaded image."""
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image file")

    width, height = image.size
    img_h = image_hash(contents)
    request_id = str(uuid.uuid4())[:8]

    # Check cache
    cached = cache.get(img_h, model, confidence)
    if cached:
        detections, elapsed = cached, 0.0
    else:
        detections, elapsed = run_detection(image, model, confidence, nms)
        cache.put(img_h, model, confidence, detections)

    annotated_b64 = None
    if return_image:
        annotated_b64 = get_annotated_b64(image, model, confidence, nms)

    thumbnail = make_thumbnail(image)
    add_to_history(request_id, model, detections, {"width": width, "height": height}, elapsed, thumbnail)

    return {
        "request_id": request_id,
        "total_objects": len(detections),
        "detections": detections,
        "image_size": {"width": width, "height": height},
        "model": model,
        "process_time_ms": round(elapsed, 1),
        "annotated_image_base64": annotated_b64,
    }


@app.post("/detect/annotated")
async def detect_and_return_image(
    file: UploadFile = File(...),
    model: str = Query("yolov8n"),
    confidence: float = Query(0.25, ge=0.05, le=0.95),
    nms: float = Query(0.45, ge=0.1, le=0.9),
):
    """Detect objects and return the annotated image directly."""
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image file")

    yolo = models.get(model)
    results = yolo(image, conf=confidence, iou=nms, verbose=False)
    annotated = results[0].plot()
    img = Image.fromarray(annotated)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Response(content=buf.getvalue(), media_type="image/jpeg")


@app.post("/detect/batch")
async def detect_batch(
    files: list[UploadFile] = File(...),
    model: str = Query("yolov8n"),
    confidence: float = Query(0.25, ge=0.05, le=0.95),
):
    """Detect objects in multiple images."""
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 images per batch")

    results = []
    for file in files:
        contents = await file.read()
        try:
            image = Image.open(io.BytesIO(contents))
            detections, elapsed = run_detection(image, model, confidence)
            results.append({
                "filename": file.filename,
                "total_objects": len(detections),
                "detections": detections,
                "process_time_ms": round(elapsed, 1),
            })
        except Exception:
            results.append({"filename": file.filename, "error": "Could not read image"})

    return {"results": results}


@app.post("/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    model: str = Query("yolov8n"),
    confidence: float = Query(0.25, ge=0.05, le=0.95),
    frame_interval: int = Query(30, ge=1, le=300, description="Process every Nth frame"),
):
    """Analyze a video file, detecting objects in every Nth frame."""
    import cv2

    contents = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_results = []
        all_objects: dict[str, int] = {}
        start_time = time.time()
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_interval == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                detections, _ = run_detection(image, model, confidence)

                for d in detections:
                    all_objects[d["class_name"]] = all_objects.get(d["class_name"], 0) + 1

                frame_results.append({
                    "frame": frame_idx,
                    "timestamp_sec": round(frame_idx / fps, 2) if fps > 0 else 0,
                    "objects": len(detections),
                    "detections": detections,
                })
            frame_idx += 1

        cap.release()
        elapsed = (time.time() - start_time) * 1000
    finally:
        os.unlink(tmp_path)

    return {
        "total_frames": total_frames,
        "total_frames_analyzed": len(frame_results),
        "fps": round(fps, 1),
        "frame_interval": frame_interval,
        "process_time_ms": round(elapsed, 1),
        "summary": {
            "object_counts": all_objects,
            "unique_objects": list(all_objects.keys()),
        },
        "frames": frame_results[:50],  # Limit response size
    }


@app.post("/describe")
async def describe_image(file: UploadFile = File(...)):
    """Get a natural language description using YOLO detections + Claude Vision."""
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image file")

    # Run YOLO
    detections, _ = run_detection(image, "yolov8n", 0.25)
    objects = [f"{d['class_name']} ({d['confidence']:.0%})" for d in detections]

    # Resize for Claude
    image.thumbnail((1024, 1024))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=80)
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    prompt = "Describe this image in detail."
    if objects:
        prompt += f" YOLO detected these objects: {', '.join(objects)}. Include these in your description."

    try:
        response = claude.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=512,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64}},
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        description = response.content[0].text
    except Exception as e:
        description = f"Could not generate description: {str(e)}"

    return {
        "description": description,
        "yolo_detections": detections,
        "total_objects": len(detections),
    }


@app.post("/compare")
async def compare_images(
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
    model: str = Query("yolov8n"),
    confidence: float = Query(0.25, ge=0.05, le=0.95),
):
    """Compare two images by detected objects (Jaccard similarity)."""
    contents1 = await file1.read()
    contents2 = await file2.read()

    img1 = Image.open(io.BytesIO(contents1))
    img2 = Image.open(io.BytesIO(contents2))

    det1, _ = run_detection(img1, model, confidence)
    det2, _ = run_detection(img2, model, confidence)

    classes1 = set(d["class_name"] for d in det1)
    classes2 = set(d["class_name"] for d in det2)

    intersection = classes1 & classes2
    union = classes1 | classes2
    similarity = len(intersection) / len(union) if union else 0.0

    return {
        "similarity": round(similarity, 3),
        "shared_objects": sorted(intersection),
        "image1_only": sorted(classes1 - classes2),
        "image2_only": sorted(classes2 - classes1),
        "image1_detections": len(det1),
        "image2_detections": len(det2),
    }


# --- WebSocket ---
@app.websocket("/ws/detect")
async def websocket_detect(
    websocket: WebSocket,
    model: str = "yolov8n",
    confidence: float = 0.25,
    nms: float = 0.45,
):
    """Real-time detection via WebSocket. Client sends base64 JPEG, server returns detections."""
    await websocket.accept()
    frame_count = 0
    start_time = time.time()

    try:
        while True:
            data = await websocket.receive_text()
            img_bytes = base64.b64decode(data)
            image = Image.open(io.BytesIO(img_bytes))

            detections, elapsed = run_detection(image, model, confidence, nms)
            annotated_b64 = get_annotated_b64(image, model, confidence, nms)

            frame_count += 1
            fps = frame_count / max(time.time() - start_time, 0.001)

            await websocket.send_json({
                "total_objects": len(detections),
                "detections": detections,
                "annotated_b64": annotated_b64,
                "process_time_ms": round(elapsed, 1),
                "fps": round(fps, 1),
            })
    except WebSocketDisconnect:
        pass


# --- Info Endpoints ---
@app.get("/models")
def list_models():
    """List all available YOLO models."""
    return {"models": models.list_models()}


@app.get("/classes")
def list_classes():
    """List all detectable COCO classes."""
    m = models.get("yolov8n")
    return {"total_classes": len(m.names), "classes": m.names}


@app.get("/history")
def get_history(limit: int = Query(50, ge=1, le=500)):
    """Get detection history."""
    return {
        "total": len(history),
        "entries": history[-limit:],
    }


@app.get("/export")
def export_history(format: str = Query("json", regex="^(json|csv)$")):
    """Export detection history as JSON or CSV."""
    if format == "json":
        export_data = [{k: v for k, v in h.items() if k != "thumbnail_b64"} for h in history]
        content = json.dumps(export_data, indent=2)
        return Response(content=content, media_type="application/json",
                        headers={"Content-Disposition": "attachment; filename=detections.json"})
    else:
        lines = ["request_id,timestamp,model,total_objects,process_time_ms"]
        for h in history:
            lines.append(f"{h['request_id']},{h['timestamp']},{h['model']},{h['total_objects']},{h['process_time_ms']}")
        content = "\n".join(lines)
        return Response(content=content, media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=detections.csv"})


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "version": "10.0.0",
        "models_loaded": sum(1 for v in models._models.values()),
        "cache_stats": {"hits": cache.hits, "misses": cache.misses, "size": len(cache._cache)},
        "history_count": len(history),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
