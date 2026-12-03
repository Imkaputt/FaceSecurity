import cv2
import os
import csv
import time
from datetime import datetime
from ultralytics import YOLO
from deepface import DeepFace

DATABASE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database")
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "events.csv")

MODEL_NAME = "ArcFace"
THRESHOLD = 0.80

# Создаем папку логов
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

def main():
    print("Загрузка YOLO...")
    yolo = YOLO("yolov8n.pt")
    
    print("Открытие камеры...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Камера не найдена!")
        return

    print("\n=== СИСТЕМА ЗАПУЩЕНА ===")
    print("1. Встаньте в кадр так, чтобы вас было видно.")
    print("2. Нажмите ПРОБЕЛ (Space), чтобы система попыталась вас распознать.")
    print("3. Нажмите 'q', чтобы выйти.\n")

    last_results = [] # Здесь будем хранить имена для отрисовки

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Ищем людей
        results = yolo(frame, classes=[0], conf=0.4, verbose=False)[0]
        
        # Рисуем рамки вокруг всех найденных людей
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
        cv2.imshow("FaceSecurity (Press SPACE to recognize)", frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        # Если нажат ПРОБЕЛ
        if key == ord(' '):
            print("\n[ТЕСТ] Начинаю распознавание по нажатию кнопки...")
            
            # Если людей не найдено
            if len(results.boxes) == 0:
                print("[ТЕСТ] YOLO не видит людей в кадре!")
                continue
                
            # Берем первого найденного человека
            box = results.boxes[0]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Вырезаем область с лицом (верхняя половина туловища)
            h = y2 - y1
            face_y2 = y1 + int(h * 0.5)
            person_crop = frame[y1:face_y2, x1:x2]
            
            # Сохраняем вырезанное лицо, чтобы посмотреть, что видит DeepFace
            cv2.imwrite("test_face.jpg", person_crop)
            print("[ТЕСТ] Фото лица сохранено как 'test_face.jpg'. Смотрите в папке проекта.")

            try:
                print("[ТЕСТ] Отправляю в DeepFace... (может занять 2-3 секунды)")
                dfs = DeepFace.find(
                    img_path=person_crop,
                    db_path=DATABASE_PATH,
                    model_name=MODEL_NAME,
                    enforce_detection=False,
                    silent=True
                )
                
                if len(dfs) > 0 and len(dfs[0]) > 0:
                    best = dfs[0].iloc[0]
                    distance = best["distance"]
                    name = os.path.basename(os.path.dirname(best["identity"]))
                    print(f"[РЕЗУЛЬТАТ] Похож на: {name} (Расстояние: {distance:.3f}, порог: {THRESHOLD})")
                    
                    if distance <= THRESHOLD:
                        print(f"[УСПЕХ] Это {name}!")
                    else:
                        print(f"[ОШИБКА] Слишком далеко (больше {THRESHOLD}). Считается Unknown.")
                else:
                    print("[РЕЗУЛЬТАТ] DeepFace не нашел совпадений в базе.")
            except Exception as e:
                print(f"[ОШИБКА] DeepFace упал: {e}")

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()