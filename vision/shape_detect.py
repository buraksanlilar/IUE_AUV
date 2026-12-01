"""
Hibrit şekil tanıma: YOLO nesneyi bulur, OpenCV kontur analizi şeklini doğrular.

YOLO kutusu kırpılır → Canny + approxPolyDP → köşe sayısına göre sınıf
(Ucgen / Kare / Dikdortgen / Besgen / Altigen / Daire).

Örnekler:
    python vision/shape_detect.py --source vision/test_images/hexagon.jpg
    python vision/shape_detect.py --source 0          # canlı kamera
    python vision/shape_detect.py --source img.jpg --no-yolo   # sadece OpenCV, tüm kare
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

DEFAULT_MODEL = Path(__file__).parent / "models" / "45epoc.pt"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def classify_shape(crop, min_area=100):
    """Kırpılmış BGR görüntüdeki ilk anlamlı konturun şekil adını döndürür."""
    # Kanal bazlı Canny: gri tonda aynı parlaklıktaki renkler (ör. mor şekil / zeytin zemin) kaybolmasın
    blur = cv2.GaussianBlur(crop, (5, 5), 0)
    edges = np.max([cv2.Canny(ch, 50, 150) for ch in cv2.split(blur)], axis=0)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))  # kopuk kenarları kapat
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < min_area:
            break
        approx = cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True)
        sides = len(approx)
        if sides == 3:
            return "Ucgen"
        if sides == 4:
            _, _, w, h = cv2.boundingRect(approx)
            return "Kare" if 0.95 <= w / h <= 1.05 else "Dikdortgen"
        if sides == 5:
            return "Besgen"
        if sides == 6:
            return "Altigen"
        return "Daire"
    return "Bilinmiyor"


def process(frame, model, conf):
    """YOLO kutularını (veya model yoksa tüm kareyi) sınıflandırıp çizer."""
    h, w = frame.shape[:2]
    boxes = [(0, 0, w, h)]
    if model is not None:
        res = model.predict(frame, conf=conf, verbose=False)[0]
        boxes = [tuple(map(int, b.xyxy[0])) for b in res.boxes]

    for x1, y1, x2, y2 in boxes:
        crop = frame[max(y1, 0):y2, max(x1, 0):x2]
        if crop.size == 0:
            continue
        name = classify_shape(crop)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(frame, name, (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="görüntü yolu veya kamera indeksi")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--no-yolo", action="store_true", help="YOLO'suz, sadece kontur analizi")
    args = ap.parse_args()

    model = None
    if not args.no_yolo:
        from ultralytics import YOLO
        model = YOLO(args.model)

    if Path(args.source).suffix.lower() in IMAGE_EXTS:
        img = cv2.imread(args.source)
        if img is None:
            raise SystemExit(f"Görüntü okunamadı: {args.source}")
        cv2.imshow("Sekil Algilama", process(img, model, args.conf))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("Sekil Algilama", process(frame, model, args.conf))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
