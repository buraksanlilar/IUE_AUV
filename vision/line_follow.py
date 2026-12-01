"""
Kablo / hat takibi — Canny + olasılıksal Hough dönüşümü.

Kameradaki çizgilerin ortalama merkezi görüntü merkezine göre
±DEADBAND piksel dışındaysa "Move Left / Move Right", içindeyse "Move Forward".

Örnek:
    python vision/line_follow.py            # webcam 0
    python vision/line_follow.py --source kayit.mp4
"""
import argparse

import cv2
import numpy as np

DEADBAND = 50  # px — merkezden bu kadar sapmaya kadar düz git


def steer(frame):
    """Çizgileri çizer, yön komutunu döndürür (None = çizgi yok)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50, minLineLength=50, maxLineGap=10)
    if lines is None:
        return None

    lines = lines.reshape(-1, 4)
    for x1, y1, x2, y2 in lines:
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    mx1, _, mx2, _ = lines.mean(axis=0)
    offset = (mx1 + mx2) / 2 - frame.shape[1] / 2
    if offset < -DEADBAND:
        return "Move Left"
    if offset > DEADBAND:
        return "Move Right"
    return "Move Forward"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="kamera indeksi veya video yolu")
    args = ap.parse_args()

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cmd = steer(frame)
        if cmd:
            color = (0, 255, 0) if cmd == "Move Forward" else (0, 0, 255)
            cv2.putText(frame, cmd, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.imshow("Line Following", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
