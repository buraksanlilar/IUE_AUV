"""
YOLOv8 nesne tespiti — fotoğraf, video veya canlı kamera.

Örnekler:
    python vision/yolo_detect.py --source vision/test_images/allShapes.jpg
    python vision/yolo_detect.py --source 0                      # webcam
    python vision/yolo_detect.py --source video.mp4 --save out.avi
    python vision/yolo_detect.py --source 0 --enhance            # su altı ön işleme

Çıkış: pencerede 'q' (video/kamera) veya herhangi bir tuş (fotoğraf).
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

DEFAULT_MODEL = Path(__file__).parent / "models" / "45epoc.pt"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def enhance_underwater(frame, darken=0.7):
    """Parlaklık bastırma + CLAHE kontrast artırma (bulanık su altı görüntüleri için)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * darken, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def annotate(model, frame, conf, enhance):
    """Tespitleri orijinal kare üzerine çizer."""
    src = enhance_underwater(frame) if enhance else frame
    result = model.predict(src, conf=conf, verbose=False)[0]
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = f"{result.names[int(box.cls[0])]} {float(box.conf[0]):.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="görüntü/video yolu veya kamera indeksi (varsayılan 0)")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="YOLO .pt dosyası")
    ap.add_argument("--conf", type=float, default=0.5, help="güven eşiği")
    ap.add_argument("--enhance", action="store_true", help="su altı ön işleme (CLAHE)")
    ap.add_argument("--save", help="çıktıyı bu dosyaya kaydet (.jpg / .avi)")
    args = ap.parse_args()

    model = YOLO(args.model)
    print("Sınıflar:", model.names)

    if Path(args.source).suffix.lower() in IMAGE_EXTS:
        img = cv2.imread(args.source)
        if img is None:
            raise SystemExit(f"Görüntü okunamadı: {args.source}")
        img = annotate(model, img, args.conf, args.enhance)
        if args.save:
            cv2.imwrite(args.save, img)
        cv2.imshow("YOLO", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Kaynak açılamadı: {args.source}")
    writer = None
    if args.save:
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"XVID"), 20.0, (w, h))

    prev = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = annotate(model, frame, args.conf, args.enhance)
        now = time.time()
        cv2.putText(frame, f"FPS: {1 / max(now - prev, 1e-6):.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        prev = now
        if writer:
            writer.write(frame)
        cv2.imshow("YOLO", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
