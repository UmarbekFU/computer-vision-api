# Computer Vision API

Multi-model object detection API built on YOLOv8 and Claude Vision with real-time WebSocket support and a tabbed web UI.

## Features

- Six YOLOv8 models: detection (nano/small/medium), segmentation, pose estimation, classification
- Lazy model loading via ModelManager -- only loads what you use
- Video analysis with configurable frame sampling and per-frame summaries
- Claude Vision integration for natural-language image descriptions
- Image comparison using Jaccard similarity of detected objects
- WebSocket endpoint for real-time webcam detection
- LRU cache (200 entries) keyed by image hash, model, and confidence
- Detection history (last 500) with JSON and CSV export
- Annotated image output with bounding boxes
- Full tabbed web UI: Upload, Camera, Video, Compare, History

## Quick Start

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your-key
uvicorn vision_api:app --port 8001
```

Open `http://localhost:8001` in your browser.

**Run tests:**

```bash
pytest test_vision.py -v
```

## Tech Stack

- **Python 3.9+** / **FastAPI** / **Uvicorn**
- **Ultralytics YOLOv8** (object detection, segmentation, pose, classification)
- **Anthropic Claude** (vision descriptions)
- **OpenCV** / **Pillow** (image processing)
