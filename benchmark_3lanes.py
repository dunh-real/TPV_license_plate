import os
import time
import glob
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import torch

from src.services.license_crop import LicensePlateDetector
from src.services.get_characters import LicensePlateRecognizer


def collect_images(root_dir: str):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(root_dir, "**", ext), recursive=True))
    return sorted(files)


def process_image(img_path: str, detector: LicensePlateDetector, recognizer: LicensePlateRecognizer):
    img = cv2.imread(img_path)
    if img is None:
        return img_path, [], False
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        detected_data = detector.detect_and_crop(img_rgb)
        plates = []
        for plate_img, _ in detected_data:
            text = recognizer.read_text(plate_img)
            plates.append(text)
    return img_path, plates, True


def main():
    data_dir = "data_test"
    images = collect_images(data_dir)
    if not images:
        print(f"No images found in {data_dir}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Found {len(images)} images. Running on device: {device}")

    t_load0 = time.perf_counter()
    detector = LicensePlateDetector("models/best.pt")
    recognizer = LicensePlateRecognizer(config_name="vgg_transformer", device=device)
    print(f"Models loaded in {time.perf_counter() - t_load0:.2f}s")

    # Warmup CUDA/model
    process_image(images[0], detector, recognizer)

    # Test 1: 3 vehicles entering at the same time (3 threads)
    sample_3 = images[:3]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(process_image, p, detector, recognizer) for p in sample_3]
        results_3 = [f.result() for f in as_completed(futures)]
    t_3 = time.perf_counter() - t0
    print(f"\n[Test 1] 3 xe vao cung luc (3 luong): {t_3:.4f}s")
    for path, plates, ok in results_3:
        print(f"  - {os.path.basename(path)}: {plates}")

    # Test 2: Full dataset with 3 threads
    t1 = time.perf_counter()
    ok_count = 0
    plate_count = 0
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(process_image, p, detector, recognizer) for p in images]
        for f in as_completed(futures):
            _, plates, ok = f.result()
            if ok:
                ok_count += 1
                plate_count += len(plates)
    t_all = time.perf_counter() - t1

    print(f"\n[Test 2] Toan bo dataset ({ok_count}/{len(images)} anh, 3 luong):")
    print(f"  - Tong thoi gian: {t_all:.2f}s")
    print(f"  - Tong so bien so doc duoc: {plate_count}")
    print(f"  - Trung binh moi anh: {(t_all / max(ok_count, 1)) * 1000:.2f}ms")
    print(f"  - Toc do: {ok_count / max(t_all, 1e-6):.2f} anh/giay")


if __name__ == "__main__":
    main()
