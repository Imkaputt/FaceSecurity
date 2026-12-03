import cv2

print("Запуск чистой камеры...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Ошибка: не могу открыть камеру")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Ошибка: не могу получить кадр")
        break
    cv2.imshow("Test Cam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()