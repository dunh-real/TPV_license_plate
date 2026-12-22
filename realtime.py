import argparse
import cv2
from pathlib import Path
from src.services.license_crop import LicensePlateDetector
from src.services.get_characters import LicensePlateRecognizer
import torch

def main():
    parser = argparse.ArgumentParser(description="License Plate Recognition on Camera or Video")
    parser.add_argument("--source", type=str, default="0", help="Camera ID (e.g. 0) or path to video file")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source

    model_path = 'models/best.pt'
    detector = LicensePlateDetector(model_path)
    recognizer = LicensePlateRecognizer(config_name = 'vgg_transformer', device = 'cuda' if torch.cuda.is_available() else 'cpu')

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Cannot open video source: {args.source}")
        return
    print("Source opened. Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detected_data = detector.detect_and_crop(frame_rgb)
        for plate_img, (x1, y1, x2, y2) in detected_data:
            text = recognizer.read_text(plate_img) # bien nay luu bien so xe nay em
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        cv2.imshow("Real-time License Plate Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()