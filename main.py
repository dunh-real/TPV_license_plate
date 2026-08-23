from pathlib import Path
from src.services.license_crop import LicensePlateDetector
from src.services.get_characters import LicensePlateRecognizer

def main():
    model_path = 'models/best.pt'
    img_path = 'ném file ảnh vào đây nha em'
    detector = LicensePlateDetector(model_path)
    recognizer = LicensePlateRecognizer(config_name = 'vgg_transformer', device = 'cpu') # dungf gpu thi em doi o day

    try:
        original_img = detector.load_image(img_path)
        cropped_plates = detector.detect_and_crop(original_img)
        texts = []

        for idx, plate_img in enumerate(cropped_plates):
            text = recognizer.read_text(plate_img)
            texts.append(text)

    except Exception as e:
        print(f"The system occurs error while executing: {e}")


if __name__ == "__main__":
    main()
