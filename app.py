import cv2
import os
import numpy as np
from datetime import datetime
from openpyxl import Workbook, load_workbook


PROJECT_DIR = os.path.dirname(__file__) 
EXCEL_FILE = os.path.join(PROJECT_DIR, "attendance.xlsx")
DATA_PATH = os.path.join(PROJECT_DIR, "data")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def init_excel():
    """Create a new Excel file if it doesn't exist"""
    if not os.path.exists(EXCEL_FILE):
        wb = Workbook()
        ws = wb.active
        ws.title = "Attendance"
        ws.append(["Name", "Date", "Time"])
        wb.save(EXCEL_FILE)

def mark_attendance(name):
    """Save Name | Date | Time to attendance.xlsx (no duplicates per day)"""
    wb = load_workbook(EXCEL_FILE)
    ws = wb.active
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] == name and row[1] == date:
            wb.save(EXCEL_FILE)
            return

    ws.append([name, date, time])
    wb.save(EXCEL_FILE)

init_excel()

def prepare_training_data(data_folder_path):
    faces = []
    labels = []
    label_dict = {}
    label_id = 0

    for person_name in os.listdir(data_folder_path):
        person_path = os.path.join(data_folder_path, person_name)

        if not os.path.isdir(person_path):
            continue

        label_dict[label_id] = person_name

        for image_name in os.listdir(person_path):
            image_path = os.path.join(person_path, image_name)
            image = cv2.imread(image_path)

            if image is None:
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            face_rects = face_cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5
            )

            for (x, y, w, h) in face_rects:
                face_roi = gray[y:y+h, x:x+w]
                face_roi = cv2.resize(face_roi, (200, 200))
                faces.append(face_roi)
                labels.append(label_id)

        label_id += 1

    return faces, labels, label_dict

faces, labels, label_dict = prepare_training_data(DATA_PATH)

if len(faces) == 0:
    print("No training data found! Please add images to the data/ folder.")
    exit()

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_rects = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

    for (x, y, w, h) in faces_rects:
        face_roi = gray[y:y+h, x:x+w]
        face_roi = cv2.resize(face_roi, (200, 200))

        try:
            label_id, confidence = recognizer.predict(face_roi)

            if confidence < 70:
                person_name = label_dict[label_id]
                mark_attendance(person_name)
            else:
                person_name = "Unknown"
        except:
            person_name = "Unknown"

        cv2.putText(
            frame, f"{person_name}", (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow("Face Recognition Attendance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()