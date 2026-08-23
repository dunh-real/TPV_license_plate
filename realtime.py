import cv2
from pathlib import Path
from src.services.license_crop import LicensePlateDetector
from src.services.get_characters import LicensePlateRecognizer
import torch

def main():
    model_path = 'models/best.pt'
    detector = LicensePlateDetector(model_path)
    recognizer = LicensePlateRecognizer(config_name = 'vgg_transformer', device = 'cuda' if torch.cuda.is_available() else 'cpu')

    # thay ID cua camera o day
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot connect to the camera!")
        return
    print("Camera connected. Press 'q' to quit")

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