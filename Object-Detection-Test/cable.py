import cv2
import numpy as np

# Kamera bağlantısını başlat
cap = cv2.VideoCapture(0)

# Bir döngü ile her kareyi analiz et
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Görüntüyü gri tonlamaya çevir
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Gri görüntüyü bulanıklaştırarak gürültü azaltma
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Canny kenar algılama ile hatları belirleyin
    edges = cv2.Canny(blurred, 50, 150)

    # Hat çizgilerinin bulunduğu alanı daha belirgin hale getirme
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50, minLineLength=50, maxLineGap=10)

    # Eğer çizgi bulunursa
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Ortadaki çizgiyi bulma
        line_center = np.mean(lines, axis=0)[0]
        center_x = (line_center[0] + line_center[2]) / 2
        center_y = (line_center[1] + line_center[3]) / 2

        # Ortada olup olmadığını kontrol et
        frame_center_x = frame.shape[1] / 2
        frame_center_y = frame.shape[0] / 2

        # Çizginin ortasına göre yön belirleme
        if center_x < frame_center_x - 50:
            cv2.putText(frame, "Move Left", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        elif center_x > frame_center_x + 50:
            cv2.putText(frame, "Move Right", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "Move Forward", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Görüntüyü ekranda göster
    cv2.imshow("Frame", frame)

    # 'q' tuşuna basınca çık
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Kaynakları serbest bırak
cap.release()
cv2.destroyAllWindows()
