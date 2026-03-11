"""
from ultralytics import YOLO

# Eğitim sırasında oluşturulan model dosyasını yükleyin
model = YOLO('./Model/45epoc.pt')  # Eğitim klasörünü kontrol edin
print(model.names)

# Kamera kaynağından 1280x720 çözünürlükte tahmin yap
results = model.predict(
    source=0,       # Kamera kaynağı
    show=True,      # Sonuçları ekranda göster
    conf=0.5
)
"""


"""
import cv2
import numpy as np

def empty(x):
    pass

# Trackbar penceresi
cv2.namedWindow("Parameters")
cv2.resizeWindow("Parameters", 640, 240)
cv2.createTrackbar("Threshold1", "Parameters", 100, 255, empty)
cv2.createTrackbar("Threshold2", "Parameters", 200, 255, empty)

# Kamerayı başlat
cap = cv2.VideoCapture(0)  # 0: Varsayılan kamera

while True:
    success, img = cap.read()
    if not success:
        print("Kameradan görüntü alınamadı.")
        break

    img = cv2.resize(img, (640, 480))
    imgContour = img.copy()

    # Blur ve griye çevirme
    imgBlur = cv2.GaussianBlur(img, (7, 7), 1)
    imgGray = cv2.cvtColor(imgBlur, cv2.COLOR_BGR2GRAY)

    # Trackbar değerlerini al
    threshold1 = cv2.getTrackbarPos("Threshold1", "Parameters")
    threshold2 = cv2.getTrackbarPos("Threshold2", "Parameters")

    # Canny kenar algılama
    imgCanny = cv2.Canny(imgGray, threshold1, threshold2)

    # Dilation işlemi
    kernel = np.ones((5, 5))
    imgDil = cv2.dilate(imgCanny, kernel, iterations=1)

    # Kontur bulma (artık imgDil üzerinden)
    contours, hierarchy = cv2.findContours(imgDil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 500:
            cv2.drawContours(imgContour, cnt, -1, (0, 255, 0), 3)
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            objCor = len(approx)

            x, y, w, h = cv2.boundingRect(approx)

            objectType = "Unknown"
            if objCor == 3:
                objectType = "Triangle"
            elif objCor == 4:
                aspRatio = w / float(h)
                if 0.95 < aspRatio < 1.05:
                    objectType = "Square"
                else:
                    objectType = "Rectangle"
            elif objCor > 4:
                objectType = "Circle"

            cv2.rectangle(imgContour, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(imgContour, objectType,
                        (x + (w // 2) - 10, y + (h // 2) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 0, 0), 2)

    # Ekrana yazdır
    cv2.imshow("Original", img)
    cv2.imshow("Canny", imgCanny)
    cv2.imshow("Dilated", imgDil)
    cv2.imshow("Contours", imgContour)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
"""

"""
import cv2
import numpy as np
from ultralytics import YOLO

def empty(x):
    pass

def interactive_shape_detection(cropped_image):
    cv2.namedWindow("Parameters")
    cv2.resizeWindow("Parameters", 640, 240)
    cv2.createTrackbar("Threshold1", "Parameters", 100, 255, empty)
    cv2.createTrackbar("Threshold2", "Parameters", 200, 255, empty)

    while True:
        threshold1 = cv2.getTrackbarPos("Threshold1", "Parameters")
        threshold2 = cv2.getTrackbarPos("Threshold2", "Parameters")

        gray = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 1)
        canny = cv2.Canny(blur, threshold1, threshold2)
        dilated = cv2.dilate(canny, np.ones((5, 5)), iterations=1)
        display = cropped_image.copy()

        contours, _ = cv2.findContours(dilated.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detected_shape = "Bilinmiyor"
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 300:
                continue
            approx = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
            sides = len(approx)

            if sides == 3:
                detected_shape = "Ucgen"
            elif sides == 4:
                x, y, w, h = cv2.boundingRect(approx)
                ratio = float(w) / h
                detected_shape = "Kare" if 0.95 <= ratio <= 1.05 else "Dikdortgen"
            elif sides == 5:
                detected_shape = "Besgen"
            elif sides == 6:
                detected_shape = "Altigen"
            else:
                detected_shape = "Daire"

            x, y, w, h = cv2.boundingRect(approx)
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(display, detected_shape, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # Bütün görselleri aynı boyuta getir (örnek: 300x300)
        standard_size = (300, 300)
        cropped_resized = cv2.resize(cropped_image, standard_size)
        canny_resized = cv2.cvtColor(cv2.resize(canny, standard_size), cv2.COLOR_GRAY2BGR)
        dilated_resized = cv2.cvtColor(cv2.resize(dilated, standard_size), cv2.COLOR_GRAY2BGR)
        display_resized = cv2.resize(display, standard_size)

        # Görselleri yatay olarak birleştir
        img_stack = np.hstack((cropped_resized, canny_resized, dilated_resized, display_resized))
        cv2.imshow("Sekil Algilama Islemleri", img_stack)

        key = cv2.waitKey(1)
        if key == ord('s'):
            break
        elif key == ord('q'):
            return None

    cv2.destroyWindow("Parameters")
    cv2.destroyWindow("Sekil Algilama Islemleri")
    return detected_shape



def detect_shapes_with_yolo_and_interactive_cv(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("Görüntü yüklenemedi!")
        return

    model = YOLO('./Model/45epoc.pt')
    results = model(image)[0]

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cropped = image[y1:y2, x1:x2]

        # Kullanıcının filtre ayarlayıp tespit yapması
        shape_name = interactive_shape_detection(cropped)
        if shape_name is None:
            break  # kullanıcı 'q' tuşuna bastıysa işlemi bitir

        # Sonuçları çiz
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(image, shape_name, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # Toplu sonuçları göster
    cv2.imshow("YOLO + Sekil Algilama (Sonuç)", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
detect_shapes_with_yolo_and_interactive_cv("./Test/allShapes.jpg")
"""


import cv2
import numpy as np
from ultralytics import YOLO
import time

def empty(x):
    pass

def interactive_shape_detection(cropped_image):
    cv2.namedWindow("Parameters")
    cv2.resizeWindow("Parameters", 640, 240)
    cv2.createTrackbar("Threshold1", "Parameters", 100, 255, empty)
    cv2.createTrackbar("Threshold2", "Parameters", 200, 255, empty)

    while True:
        threshold1 = cv2.getTrackbarPos("Threshold1", "Parameters")
        threshold2 = cv2.getTrackbarPos("Threshold2", "Parameters")

        gray = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 1)
        canny = cv2.Canny(blur, threshold1, threshold2)
        dilated = cv2.dilate(canny, np.ones((5, 5)), iterations=1)
        display = cropped_image.copy()

        contours, _ = cv2.findContours(dilated.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detected_shape = "Bilinmiyor"
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 300:
                continue
            approx = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
            sides = len(approx)

            if sides == 3:
                detected_shape = "Ucgen"
            elif sides == 4:
                x, y, w, h = cv2.boundingRect(approx)
                ratio = float(w) / h
                detected_shape = "Kare" if 0.95 <= ratio <= 1.05 else "Dikdortgen"
            elif sides == 5:
                detected_shape = "Besgen"
            elif sides == 6:
                detected_shape = "Altigen"
            else:
                detected_shape = "Daire"

            x, y, w, h = cv2.boundingRect(approx)
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(display, detected_shape, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # Görüntüleri birleştir
        standard_size = (300, 300)
        canny_resized = cv2.cvtColor(cv2.resize(canny, standard_size), cv2.COLOR_GRAY2BGR)
        dilated_resized = cv2.cvtColor(cv2.resize(dilated, standard_size), cv2.COLOR_GRAY2BGR)
        display_resized = cv2.resize(display, standard_size)

        # 4. panel: Şekil adını yazan boş görsel
        result_panel = np.ones((300, 300, 3), dtype=np.uint8) * 255  # beyaz arkaplan
        cv2.putText(result_panel, f"Sonuc: {detected_shape}", (30, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)

        # Hepsini yatay olarak birleştir
        stack = np.hstack((display_resized, canny_resized, dilated_resized, result_panel))
        cv2.imshow("Sekil Algilama Islemleri", stack)

        key = cv2.waitKey(1)
        if key == ord('s'):
            break
        elif key == ord('q'):
            return None

    cv2.destroyWindow("Parameters")
    cv2.destroyWindow("Sekil Algilama Islemleri")
    return detected_shape

def detect_shapes_live():
    cap = cv2.VideoCapture(0)
    model = YOLO('./Model/45epoc.pt')
    save_counter = 0

    while True:
        success, frame = cap.read()
        if not success:
            print("Kameradan görüntü alınamadı.")
            break

        results = model(frame, stream=True,conf=0.65)

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cropped = frame[y1:y2, x1:x2]

                # Crop'lanan görüntüyü kaydet (isteğe bağlı)
                save_path = f"./cropped/crop_{save_counter}.jpg"
                cv2.imwrite(save_path, cropped)
                save_counter += 1

                # Şekil algılama
                shape_name = interactive_shape_detection(cropped)
                if shape_name is None:
                    cap.release()
                    cv2.destroyAllWindows()
                    return

                # Ana görüntüye yaz
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(frame, shape_name, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.imshow("Canli Sekil Algilama (YOLO + OpenCV)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

detect_shapes_live()
"""
#YOLO VE OPENCV
import cv2
import numpy as np
from ultralytics import YOLO

# Şekil sınıflandırma fonksiyonu (sadece bir kırpılmış bölge için)
def detect_shape_from_crop(cropped_image):
    gray = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        if cv2.contourArea(contour) < 100:
            continue

        approx = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
        sides = len(approx)

        if sides == 3:
            return "Ucgen"
        elif sides == 4:
            x, y, w, h = cv2.boundingRect(approx)
            ratio = float(w) / h
            return "Kare" if 0.95 <= ratio <= 1.05 else "Dikdortgen"
        elif sides == 5:
            return "Besgen"
        elif sides == 6:
            return "Altigen"
        else:
            return "Daire"
    return "Bilinmiyor"

# YOLO + klasik şekil tanıma sistemi
def detect_shapes_with_yolo_and_cv(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("Görüntü yüklenemedi!")
        return

    model = YOLO('./Model/45epoc.pt')
    results = model(image)[0]

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cropped = image[y1:y2, x1:x2]

        # Klasik yöntemle şekil sınıflandır
        shape_name = detect_shape_from_crop(cropped)

        # Çiz ve etiketle
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(image, shape_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # Göster
    cv2.imshow("YOLO + Sekil Algilama", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Örnek kullanım
detect_shapes_with_yolo_and_cv("./Test/hexagon.jpg")
"""
















"""
import cv2
from ultralytics import YOLO


def detect_objects_in_photo(image_path):
    image_orig = cv2.imread(image_path)

    yolo_model = YOLO('./Model/45epoc.pt')

    results = yolo_model(image_orig)

    for result in results:
        classes = result.names
        cls = result.boxes.cls
        conf = result.boxes.conf
        detections = result.boxes.xyxy

        for pos, detection in enumerate(detections):
            if conf[pos] >= 0.5:
                xmin, ymin, xmax, ymax = detection
                label = f"{classes[int(cls[pos])]} {conf[pos]:.2f}"
                color = (0, int(cls[pos]), 255)
                cv2.rectangle(image_orig, (int(xmin), int(ymin)), (int(xmax), int(ymax)), color, 2)
                cv2.putText(image_orig, label, (int(xmin), int(ymin) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                            cv2.LINE_AA)

    result_path = "./Result/resultShape.jpg"
    cv2.imwrite(result_path, image_orig)
    return result_path


def detect_objects_in_video(video_path):

    yolo_model = YOLO('./Model/yolov8n.pt')

    video_capture = cv2.VideoCapture(video_path)
    width = int(video_capture.get(3))
    height = int(video_capture.get(4))
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    result_video_path = "detected_objects_video2.avi"
    out = cv2.VideoWriter(result_video_path, fourcc, 20.0, (width, height))

    while True:
        ret, frame = video_capture.read()
        if not ret:
            break
        results = yolo_model(frame)

        for result in results:
            classes = result.names
            cls = result.boxes.cls
            conf = result.boxes.conf
            detections = result.boxes.xyxy

            for pos, detection in enumerate(detections):
                if conf[pos] >= 0.5:
                    xmin, ymin, xmax, ymax = detection
                    label = f"{classes[int(cls[pos])]} {conf[pos]:.2f}"
                    color = (0, int(cls[pos]), 255)
                    cv2.rectangle(frame, (int(xmin), int(ymin)), (int(xmax), int(ymax)), color, 2)
                    cv2.putText(frame, label, (int(xmin), int(ymin) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                                cv2.LINE_AA)

        out.write(frame)
    video_capture.release()
    out.release()

    return result_video_path


def detect_objects_and_plot(path_orig):
    image_orig = cv2.imread(path_orig)

    yolo_model = YOLO('./Model/yolov8n.pt')

    results = yolo_model(image_orig)

    for result in results:
        classes = result.names
        cls = result.boxes.cls
        conf = result.boxes.conf
        detections = result.boxes.xyxy

        for pos, detection in enumerate(detections):
            if conf[pos] >= 0.5:
                xmin, ymin, xmax, ymax = detection
                label = f"{classes[int(cls[pos])]} {conf[pos]:.2f}"
                color = (0, int(cls[pos]), 255)
                cv2.rectangle(image_orig, (int(xmin), int(ymin)), (int(xmax), int(ymax)), color, 2)
                cv2.putText(image_orig, label, (int(xmin), int(ymin) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                            cv2.LINE_AA)

    cv2.imshow("Teste", image_orig)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def detect_objects_from_camera():
    # Kamerayı aç (0 genellikle varsayılan kameradır, başka bir kameraya erişim için farklı numara kullanılabilir)
    video_capture = cv2.VideoCapture(0)  # Kameranın indeksini buradan değiştirebilirsiniz (örneğin 1, 2 vs.)
    yolo_model = YOLO('./Model/45epoc.pt')
    if not video_capture.isOpened():
        print("Kamera açılamadı!")
        return

    # Kamera çözünürlüğünü al
    width = int(video_capture.get(3))
    height = int(video_capture.get(4))

    # Video kaydını çıkış için ayarla
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    result_video_path = "detected_objects_camera.avi"
    out = cv2.VideoWriter(result_video_path, fourcc, 20.0, (width, height))

    while True:
        # Kameradan bir kare oku
        ret, frame = video_capture.read()
        if not ret:
            break

        # YOLO modelini kullanarak nesne tespiti yap
        results = yolo_model(frame)

        for result in results:
            classes = result.names
            cls = result.boxes.cls
            conf = result.boxes.conf
            detections = result.boxes.xyxy

            for pos, detection in enumerate(detections):
                if conf[pos] >= 0.5:
                    xmin, ymin, xmax, ymax = detection
                    label = f"{classes[int(cls[pos])]} {conf[pos]:.2f}"
                    color = (0, int(cls[pos]), 255)
                    cv2.rectangle(frame, (int(xmin), int(ymin)), (int(xmax), int(ymax)), color, 2)
                    cv2.putText(frame, label, (int(xmin), int(ymin) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                                cv2.LINE_AA)

        # İşlenmiş kareyi videoya yaz
        out.write(frame)

        # İşlenmiş kareyi ekranda göster
        cv2.imshow("Kamera ile Nesne Tespiti", frame)

        # Çıkmak için 'q' tuşuna basılmasını bekle
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Kamerayı ve yazıcıyı serbest bırak
    video_capture.release()
    out.release()

    cv2.destroyAllWindows()
    return result_video_path

if __name__ == "__main__":
    # Kullanmak istediğin fonksiyonu çağır
    # Örnek: Fotoğraf üzerinde nesne tespiti
    #photo_path = "Test_Img/shapes_and_colors.png"  # Buraya kendi test fotoğrafını koy
    #result_photo = detect_objects_in_photo(photo_path)
    #print(f"İşlenmiş fotoğraf kaydedildi: {result_photo}")

    # Eğer video denemek istersen:
    #video_path = "./TestData/knifeTestVideo.mp4"
    #result_video = detect_objects_in_video(video_path)
    #print(f"İşlenmiş video kaydedildi: {result_video}")

    result_video = detect_objects_from_camera()
    print(f"İşlenmiş video kaydedildi: {result_video}")

    # Eğer sadece görüntü çizdirip ekranda göstermek istersen:
    # detect_objects_and_plot(photo_path)
"""


















"""
from ultralytics import YOLO
import cv2
import numpy as np
import time


# DaCoLT benzeri ön işleme fonksiyonu
def brightness_guided_preprocessing(frame, darken_factor=0.7):
    # HSV'ye çevir
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # V kanalını azalt (karartma)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * darken_factor, 0, 255)

    # Geri BGR'ye çevir
    darkened = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # Gri tona çevir
    gray = cv2.cvtColor(darkened, cv2.COLOR_BGR2GRAY)

    # CLAHE uygulayarak kontrast artır
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast_enhanced = clahe.apply(gray)

    # Tekrar 3 kanala çıkar (model renkli görüntü bekliyor olabilir)
    processed_frame = cv2.cvtColor(contrast_enhanced, cv2.COLOR_GRAY2BGR)

    return processed_frame


# Model yükle
model = YOLO('../Model/knifeModel(epoc=50,img=1280,4000).pt')

cap = cv2.VideoCapture(0)


prev_time = 0
class_names = model.names

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 📸 Ön İşleme: DaCoLT
    processed_frame = brightness_guided_preprocessing(frame)

    # Model ile tahmin
    results = model.predict(
        source=processed_frame,
        conf=0.4,
        iou=0.4,
        imgsz=680,
        show=False,
        verbose=False
    )

    result = results[0]
    boxes = result.boxes
    annotated_frame = frame.copy()  # Orijinal frame üzerine çizim yapılacak

    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = f"{class_names[cls_id]}: %{conf * 100:.1f}"
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(annotated_frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    cv2.putText(annotated_frame, f"FPS: {fps:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.imshow("YOLOv8 Live Detection (Preprocessed)", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
"""














"""


# İki farklı modeli yükle
model1 = YOLO("yolov8l.pt")  # Large model, COCO dataset ile eğitilmiş
model2 = YOLO("bestGun.pt")  # Silah tespiti için özel model

# Ekran yakalama için mss başlat
sct = mss.mss()
mon = sct.monitors[1]

# Pencere ayarları (Çeyrek ekran boyutunda aç)
window_name = "Multi YOLO Detection"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, mon["width"] // 2, mon["height"] // 2)

while True:
    # Ekran görüntüsünü al
    screen = sct.grab(mon)

    # Görüntüyü numpy array'e çevir ve renk dönüşümü yap
    frame = np.array(screen)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    # İlk modelin tahmini (Genel nesne tanıma)
    results1 = model1.predict(frame, imgsz=1280, conf=0.3, iou=0.3)

    # İkinci modelin tahmini (Silah tespiti)
    results2 = model2.predict(frame, imgsz=1280, conf=0.25, iou=0.3)

    # Sonuçları çizebilmek için görüntüyü kopyala
    output_frame = frame.copy()

    # İlk modelin tespit ettiği nesneleri çiz
    for result in results1:
        output_frame = result.plot()

    # İkinci modelin tespit ettiği nesneleri çiz
    for result in results2:
        output_frame = result.plot()

    # OpenCV ile göster
    cv2.imshow(window_name, output_frame)

    # Çıkış için ESC tuşuna bas
    if cv2.waitKey(1) & 0xFF == 27:
        break

cv2.destroyAllWindows()
"""


"""
import cv2
import numpy as np

cap = cv2.VideoCapture(0)  # Kamera aç

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Gri tonlamalı ve blur uygula
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Eşikleme (threshold) ile siyah çizgiyi bul
    _, thresh = cv2.threshold(blurred, 60, 255, cv2.THRESH_BINARY_INV)

    # Konturları bul
    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # En büyük konturu al (çizgi olarak kabul et)
        largest_contour = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest_contour)

        if M["m00"] != 0:
            # Çizginin merkezini bul
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

            # Motor kontrolü simülasyonu
            width = frame.shape[1]
            if cx < width // 3:
                print("SOLA DÖN")
            elif cx > 2 * width // 3:
                print("SAĞA DÖN")
            else:
                print("DÜZ GİT")

    cv2.imshow("Line Following", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
"""
