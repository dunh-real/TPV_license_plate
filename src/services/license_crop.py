# import sys
# import os
# import cv2
# from pathlib import Path
# import matplotlib.pyplot as plt
# from PIL import Image
# from vietocr.tool.predictor import Predictor
# from vietocr.tool.config import Cfg

# ROOT = Path(__file__).resolve().parents[2]
# current_dir = os.path.dirname(os.path.abspath(__file__))
# models_dir = os.path.dirname(os.path.dirname(current_dir))
# sys.path.append(models_dir)
# from models.yolov8 import YOLOv8n

# # step 1: get image
# img_path = "../../data/test//images/1_IWTM_jpg.rf.b4686eb73b2f557fd8129407cf9c52c3.jpg"
# img = cv2.imread('../../data/test//images/1_IWTM_jpg.rf.b4686eb73b2f557fd8129407cf9c52c3.jpg')
# img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# # step 2: predict the license area
# model = YOLOv8n(str(ROOT / "models" / "best.pt"))
# results = model.predict(image = img)
# config = Cfg.load_config_from_name('vgg_transformer')
# config['device'] = 'cpu'
# detector = Predictor(config)

# # print the license area
# for r in results:
#     print("Number of plates: ", len(r.boxes))
#     print(r.boxes.xyxy) # box coordinate
#     print(type(r.boxes.xyxy))
    
#     # get coordinates of bounding box
#     x1, y1, x2, y2 = map(int, r.boxes.xyxy[0])
#     print(x1, y1, x2, y2)
#     print(r.boxes.conf) # reliability score
    
#     # crop the license
#     license_plate = img[y1:y2, x1:x2]
    
#     # show the plate image
#     plt.figure(figsize = (4, 2))
#     plt.imshow(license_plate)
#     plt.axis("off")
#     plt.title("license plate")
#     plt.show()
    
#     # convert image to the PIL Image format for VietOCR
#     license_plate_pil = Image.fromarray(license_plate)
    
#     # detect characters in the license
#     text = detector.predict(license_plate_pil)
#     print("bien so: ", text)

# def crop_license(img_path):
#     img = cv2.imread(img_path)
#     results = model.predict(img)
#     licenses = []
#     for r in results:
#         x1, y1, x2, y2 = map(int, r.boxes.xyxy[0])
#         licenses.append()
#     return None

import sys
import os
import cv2
from pathlib import Path

# cofig the path to the yolo model
ROOT = Path(__file__).resolve().parents[2]
current_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.dirname(os.path.dirname(current_dir))
if models_dir not in sys.path:
    sys.path.append(models_dir)

from models.yolov8 import YOLOv8n

class LicensePlateDetector:
    def __init__(self, model_path = str):
        self.model = YOLOv8n(model_path)

    def load_image(self, img_path: str):
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Cannot load the image from : {img_path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def detect_and_crop(self, image):
        results = self.model.predict(image = image, verbose = False)
        cropped_plates = []

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                # conf = box.conf[0].item() if hasattr(box, 'conf') else 0.0

                license_plate = image[y1:y2, x1:x2]
                cropped_plates.append((license_plate, (x1, y1, x2, y2)))

        return cropped_plates

    