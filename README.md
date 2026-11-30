# Object Detection and Tracking

A Python computer-vision project that detects objects in images and videos and tracks detected objects across video frames using **YOLOv8** and **OpenCV**.

## Features

- Detects 80 common object classes from the COCO dataset (depending on the selected model).
- Processes a video file, webcam stream, or a single image.
- Tracks objects across video frames and displays tracking IDs.
- Draws bounding boxes, class labels, confidence scores, and tracking IDs.
- Saves annotated video or image output.
- Adjustable confidence threshold and model weights.
- Supports CPU and compatible NVIDIA GPU environments.

## Project structure

```text
CodeAlpha_ObjectDetection/
├── app.py              # Detection and tracking application
├── requirements.txt    # Python dependencies
├── .gitignore          # Files excluded from Git
└── README.md           # Project documentation
```

## 1. Requirements

- Python 3.9–3.12 (recommended)
- pip
- A webcam or a video/image file
- Internet access on the first run to download the pretrained YOLO model

## 2. Installation

Clone the repository:

```bash
git clone https://github.com/LaibaSarwar712/CodeAlpha_ObjectDetection.git
cd CodeAlpha_ObjectDetection
```

Create and activate a virtual environment (recommended):

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 3. Run the project

### Webcam detection and tracking

```bash
python app.py --source 0
```

### Track objects in a video

```bash
python app.py --source path/to/video.mp4
```

### Detect objects in an image

```bash
python app.py --source path/to/image.jpg --no-track
```

### Save annotated output

```bash
python app.py --source path/to/video.mp4 --output outputs/tracked_video.mp4
```

### Use a different model or confidence threshold

```bash
python app.py --source 0 --model yolov8s.pt --confidence 0.4
```

The default model is `yolov8n.pt`. Ultralytics downloads the weights automatically on the first run if they are not already available locally.

## 4. Command-line options

| Option | Description | Default |
|---|---|---|
| `--source` | Webcam index, image path, or video path | `0` |
| `--model` | YOLO model/weights path | `yolov8n.pt` |
| `--confidence` | Minimum detection confidence (0–1) | `0.35` |
| `--output` | Optional output file path | No saved file |
| `--no-track` | Run detection without object tracking | Tracking enabled |

Press **Q** or **Esc** to close the display window.

## 5. How it works

1. **Input:** OpenCV reads frames from the webcam, video, or image.
2. **Inference:** YOLOv8 analyses each frame and predicts object locations and classes.
3. **Tracking:** For video streams, the Ultralytics tracking pipeline associates detections between frames and assigns tracking IDs.
4. **Visualization:** OpenCV draws bounding boxes, labels, confidence values, and IDs.
5. **Output:** The annotated frames are displayed and can optionally be written to a video or image file.

## 6. Example use cases

- Counting and monitoring people in a video.
- Tracking vehicles in traffic footage.
- Detecting everyday objects in images.
- Exploring real-time computer-vision applications.

## 7. Troubleshooting

- **Camera does not open:** Check camera permissions and try another index, such as `--source 1`.
- **Model download fails:** Check your internet connection, then run the command again.
- **Slow processing:** Use the lightweight `yolov8n.pt` model, reduce video resolution, or use a supported GPU.
- **Missing module:** Activate your virtual environment and run `pip install -r requirements.txt` again.
- **GUI/display error:** Run on a desktop environment with display support; headless environments may not support `cv2.imshow`.

## Technologies

- Python
- Ultralytics YOLOv8
- OpenCV
- NumPy

## Learning outcomes

This project demonstrates object detection, video-frame processing, multi-object tracking, confidence thresholds, model inference, and visualization with Python.

## Disclaimer

This is an educational computer-vision project. Detection quality depends on lighting, camera angle, video quality, and the selected model. It should not be used as the sole basis for safety-critical decisions.

## Author

**Laiba Sarwar**  
GitHub: [@LaibaSarwar712](https://github.com/LaibaSarwar712)

---

If you find this project useful, feel free to star the repository.
