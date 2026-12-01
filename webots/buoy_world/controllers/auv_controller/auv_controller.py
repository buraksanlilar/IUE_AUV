from controller import Robot
import cv2
import numpy as np

# Robot ve timestep
robot = Robot()
TIME_STEP = 32

# Kamerayı başlat
camera = robot.getDevice("Test_Camera")
camera.enable(TIME_STEP)
width = camera.getWidth()
height = camera.getHeight()

print("Kamera başlatıldı, görüntü gösterilecek...")

while robot.step(TIME_STEP) != -1:
    image = camera.getImage()
    
    # Webots image'ı byte dizisi → numpy dizisine çevir
    img_array = np.frombuffer(image, np.uint8).reshape((height, width, 4))  # RGBA
    
    # Alpha kanalını kaldır, sadece RGB kullan
    rgb_image = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)

    # Görüntüyü pencereye bastır
    cv2.imshow("Webots Camera", rgb_image)

    # ESC tuşu ile çık
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Temizlik
cv2.destroyAllWindows()
