import os
import time
import glob
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import torch

from src.services.license_crop import LicensePlateDetector
from src.services.get_characters import LicensePlateRecognizer

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler("logs/gate_3lanes.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("Gate3Lanes")


class GateService3Lanes:
    def __init__(self, yolo_model_path: str = "models/best.pt"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.detector = LicensePlateDetector(yolo_model_path)
        self.recognizer = LicensePlateRecognizer(device=device)
        self._ocr_lock = threading.Lock()

    def handle_card_tap(self, lane_id: int, card_id: str, image_path: str):
        t0 = time.perf_counter()
        img = cv2.imread(image_path)
        if img is None:
            return {
                "lane": lane_id,
                "card_id": card_id,
                "image": os.path.basename(image_path),
                "plates": [],
                "elapsed_ms": 0.0,
                "error": "Cannot read image",
            }

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        with self._ocr_lock:
            detected_data = self.detector.detect_and_crop(img_rgb)
            plates = [self.recognizer.read_text(crop) for crop, _ in detected_data]

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            f"Lane {lane_id} | Card={card_id} | File={os.path.basename(image_path)} | Plates={plates} | {elapsed_ms:.1f}ms"
        )
        return {
            "lane": lane_id,
            "card_id": card_id,
            "image": os.path.basename(image_path),
            "plates": plates,
            "elapsed_ms": elapsed_ms,
        }


def main():
    t_init = time.perf_counter()
    service = GateService3Lanes("models/best.pt")
    print(f"GateService3Lanes initialized in {time.perf_counter() - t_init:.2f}s")

    samples = sorted(glob.glob("test1_samples/*"))
    if len(samples) < 3:
        print("Need at least 3 images in test1_samples/")
        return

    # Warmup
    service.handle_card_tap(1, "CARD_WARMUP", samples[0])

    # Simulate 3 vehicles tapping cards simultaneously at Lane 1, Lane 2, Lane 3
    events = [
        (1, "CARD_001", samples[0]),
        (2, "CARD_002", samples[1]),
        (3, "CARD_003", samples[2]),
    ]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(service.handle_card_tap, lane, card, img) for lane, card, img in events]
        results = sorted([f.result() for f in as_completed(futures)], key=lambda x: x["lane"])
    total_ms = (time.perf_counter() - t0) * 1000

    print(f"\n[3-Lane Concurrent Check-in] Total wall time: {total_ms:.1f}ms")
    for r in results:
        print(f"  Lane {r['lane']} | {r['card_id']} | {r['image']} -> {r['plates']} ({r['elapsed_ms']:.1f}ms)")


if __name__ == "__main__":
    main()
