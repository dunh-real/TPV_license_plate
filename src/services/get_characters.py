from PIL import Image
from vietocr.tool.predictor import Predictor
from vietocr.tool.config import Cfg

class LicensePlateRecognizer:
    def __init__(self, config_name: str = 'vgg_transformer', device: str = 'cpu'):
        config = Cfg.load_config_from_name(config_name)
        config['device'] = device
        self.detector = Predictor(config)

    def read_text(self, cropped_image):
        license_plate_pil = Image.fromarray(cropped_image)
        text = self.detector.predict(license_plate_pil)
        return text
    