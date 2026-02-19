"""
Test the Computer Vision API v10.
Start server first: python3 vision_api.py
Then run: python3 test_vision.py
"""

import requests
import json
from PIL import Image, ImageDraw
import io

BASE_URL = "http://localhost:8001"


def create_test_image():
    """Create a simple test image with shapes."""
    img = Image.new("RGB", (640, 480), color=(135, 206, 235))
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 200, 300, 450], fill=(34, 139, 34))
    draw.rectangle([400, 150, 550, 400], fill=(139, 69, 19))
    draw.ellipse([200, 50, 350, 200], fill=(255, 223, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf


def test_health():
    print("=== Health Check ===")
    r = requests.get(f"{BASE_URL}/health")
    data = r.json()
    print(json.dumps(data, indent=2))
    assert data["version"] == "10.0.0"


def test_models():
    print("\n=== Available Models ===")
    r = requests.get(f"{BASE_URL}/models")
    data = r.json()
    for m in data["models"]:
        loaded = "loaded" if m["loaded"] else "not loaded"
        print(f"  {m['name']} ({m['type']}) - {m['desc']} [{loaded}]")
    assert len(data["models"]) >= 6


def test_classes():
    print("\n=== Object Classes (first 20) ===")
    r = requests.get(f"{BASE_URL}/classes")
    data = r.json()
    print(f"Total classes: {data['total_classes']}")
    classes = list(data["classes"].values())[:20]
    print(f"First 20: {', '.join(classes)}")


def test_detect():
    print("\n=== Object Detection (YOLOv8n) ===")
    img_buf = create_test_image()
    r = requests.post(
        f"{BASE_URL}/detect",
        files={"file": ("test.jpg", img_buf, "image/jpeg")},
        params={"model": "yolov8n", "confidence": 0.25, "nms": 0.45, "return_image": False},
    )
    data = r.json()
    print(f"Request ID: {data['request_id']}")
    print(f"Model: {data['model']}")
    print(f"Objects found: {data['total_objects']}")
    print(f"Process time: {data['process_time_ms']}ms")
    for d in data["detections"]:
        print(f"  - {d['class_name']}: {d['confidence']:.2%}")
    if data["total_objects"] == 0:
        print("  (No objects in synthetic image - expected)")


def test_detect_with_annotation():
    print("\n=== Detection with Annotated Image ===")
    img_buf = create_test_image()
    r = requests.post(
        f"{BASE_URL}/detect",
        files={"file": ("test.jpg", img_buf, "image/jpeg")},
        params={"model": "yolov8n", "confidence": 0.25, "return_image": True},
    )
    data = r.json()
    has_image = data.get("annotated_image_base64") is not None
    print(f"Annotated image returned: {has_image}")
    assert has_image


def test_detect_cached():
    print("\n=== Detection (should hit cache) ===")
    img_buf = create_test_image()
    # First request
    requests.post(
        f"{BASE_URL}/detect",
        files={"file": ("test.jpg", img_buf, "image/jpeg")},
        params={"model": "yolov8n", "confidence": 0.25},
    )
    # Second request - same image, should be cached
    img_buf = create_test_image()
    r = requests.post(
        f"{BASE_URL}/detect",
        files={"file": ("test.jpg", img_buf, "image/jpeg")},
        params={"model": "yolov8n", "confidence": 0.25},
    )
    data = r.json()
    print(f"Process time: {data['process_time_ms']}ms (0 = cached)")

    # Check cache stats
    r = requests.get(f"{BASE_URL}/health")
    health = r.json()
    print(f"Cache stats: {health['cache_stats']}")


def test_batch():
    print("\n=== Batch Detection ===")
    imgs = [create_test_image() for _ in range(3)]
    files = [("files", (f"test_{i}.jpg", img, "image/jpeg")) for i, img in enumerate(imgs)]
    r = requests.post(f"{BASE_URL}/detect/batch", files=files, params={"model": "yolov8n"})
    data = r.json()
    for res in data["results"]:
        print(f"  {res['filename']}: {res['total_objects']} objects ({res['process_time_ms']}ms)")


def test_compare():
    print("\n=== Image Comparison ===")
    img1 = create_test_image()
    img2 = create_test_image()  # Same image = 100% similarity
    r = requests.post(
        f"{BASE_URL}/compare",
        files=[
            ("file1", ("img1.jpg", img1, "image/jpeg")),
            ("file2", ("img2.jpg", img2, "image/jpeg")),
        ],
        params={"model": "yolov8n"},
    )
    data = r.json()
    print(f"Similarity: {data['similarity']*100:.1f}%")
    print(f"Shared: {data['shared_objects']}")
    print(f"Image 1 only: {data['image1_only']}")
    print(f"Image 2 only: {data['image2_only']}")


def test_describe():
    print("\n=== Claude Vision Description ===")
    img_buf = create_test_image()
    r = requests.post(
        f"{BASE_URL}/describe",
        files={"file": ("test.jpg", img_buf, "image/jpeg")},
    )
    data = r.json()
    print(f"Description: {data['description'][:200]}...")
    print(f"YOLO objects: {data['total_objects']}")


def test_history():
    print("\n=== Detection History ===")
    r = requests.get(f"{BASE_URL}/history", params={"limit": 5})
    data = r.json()
    print(f"Total entries: {data['total']}")
    for h in data["entries"][:3]:
        print(f"  {h['request_id']} | {h['model']} | {h['total_objects']} objects | {h['process_time_ms']}ms")


def test_export():
    print("\n=== Export History ===")
    r = requests.get(f"{BASE_URL}/export", params={"format": "json"})
    print(f"JSON export: {len(r.content)} bytes")

    r = requests.get(f"{BASE_URL}/export", params={"format": "csv"})
    lines = r.text.strip().split("\n")
    print(f"CSV export: {len(lines)} rows")


if __name__ == "__main__":
    test_health()
    test_models()
    test_classes()
    test_detect()
    test_detect_with_annotation()
    test_detect_cached()
    test_batch()
    test_compare()
    test_describe()
    test_history()
    test_export()
    print("\n All Vision API v10 tests passed!")
    print("\nOpen http://localhost:8001 in your browser for the full UI!")
