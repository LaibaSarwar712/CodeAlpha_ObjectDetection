"""
Object Detection and Tracking
-----------------------------
Detect objects in images, videos, or a webcam stream with YOLOv8.
For video/webcam input, detections can be tracked across frames.
"""

import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect and track objects with YOLOv8 and OpenCV."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (0), image path, or video path. Default: 0",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO weights file or model name. Default: yolov8n.pt",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="Minimum confidence threshold from 0 to 1. Default: 0.35",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path for saving the annotated image/video.",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Disable tracking and perform detection only.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Do not open a display window (useful on headless systems).",
    )
    return parser.parse_args()


def resolve_source(source):
    """Convert a numeric source string into a webcam index."""
    return int(source) if source.isdigit() else source


def run_image(model, source, confidence, output, display):
    image_path = Path(source)
    frame = cv2.imread(str(image_path))

    if frame is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    results = model.predict(source=frame, conf=confidence, verbose=False)
    annotated = results[0].plot()

    if output:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), annotated):
            raise RuntimeError(f"Could not save output image: {output_path}")
        print(f"Saved annotated image to: {output_path}")

    if display:
        cv2.imshow("YOLOv8 Object Detection", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    print(f"Detection completed. Objects detected: {len(results[0].boxes)}")


def run_video(model, source, confidence, output, tracking, display):
    capture = cv2.VideoCapture(source)

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open video source: {source}. "
            "Check the file path or try another webcam index."
        )

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps != fps:
        fps = 30.0

    writer = None
    output_path = Path(output) if output else None
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    frame_count = 0
    print("Processing started. Press Q or Esc in the video window to stop.")

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            if tracking:
                results = model.track(
                    source=frame,
                    conf=confidence,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False,
                )
            else:
                results = model.predict(
                    source=frame,
                    conf=confidence,
                    verbose=False,
                )

            annotated = results[0].plot()

            if output_path and writer is None:
                height, width = annotated.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(output_path), fourcc, fps, (width, height)
                )
                if not writer.isOpened():
                    raise RuntimeError(
                        f"Could not create output video: {output_path}"
                    )

            if writer is not None:
                writer.write(annotated)

            frame_count += 1

            if display:
                cv2.imshow("YOLOv8 Object Detection and Tracking", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break

    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    print(f"Processed {frame_count} frames.")
    if output_path and frame_count:
        print(f"Saved annotated video to: {output_path}")


def main():
    args = parse_args()

    if not 0 <= args.confidence <= 1:
        print("Error: --confidence must be between 0 and 1.")
        sys.exit(2)

    source = resolve_source(args.source)

    print(f"Loading model: {args.model}")
    model = YOLO(args.model)

    if isinstance(source, str) and Path(source).suffix.lower() in IMAGE_EXTENSIONS:
        run_image(
            model=model,
            source=source,
            confidence=args.confidence,
            output=args.output,
            display=not args.no_display,
        )
    else:
        run_video(
            model=model,
            source=source,
            confidence=args.confidence,
            output=args.output,
            tracking=not args.no_track,
            display=not args.no_display,
        )


if __name__ == "__main__":
    main()
