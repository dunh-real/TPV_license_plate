import os
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from paddleocr import PaddleOCR


class LicensePlateRecognizer:
    def __init__(self, config_name: str = 'ppocr_v6', device: str = 'cpu'):
        self.ocr = PaddleOCR(
            lang='en',
            enable_mkldnn=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    def read_text(self, cropped_image) -> str:
        res = self.ocr.predict(cropped_image)
        texts = []
        for r in res:
            texts.extend(r.get('rec_texts', []))
        return ''.join(texts)
