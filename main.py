import cv2
import face_recognition
import numpy as np

TOLERANCE = 0.6
process_every_n = 2
frame_count = 0
status_text = "Processing"

Sean = face_recognition.load_image_file("Sean1.png")
Sean_encoding = face_recognition.face_encodings(Sean)[0]
Sean_loc = face_recognition.face_locations(Sean)



cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    small = cv2.resize(frame, (0, 0), fx = 0.25, fy = 0.25)
    rgb_small = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)

    if frame_count % process_every_n == 0:
        locations = face_recognition.face_locations(rgb_small, model = "hog")
        encodings = face_recognition.face_encodings(rgb_small, locations)


        for (face_encoding, (top, right, bottom, left)) in zip(encodings, locations):
            match = face_recognition.compare_faces([Sean_encoding], face_encoding, tolerance = TOLERANCE)
            if match[0]:
                box_color = (0, 255, 0)
                status_text = "Welcome"
                print(status_text)

            else:
                box_color = (0, 0, 255)
                status_text = "Unknown Person"
                print(status_text)

            top, right, bottom, left = top * 4, right * 4, bottom * 4, left * 4
            cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
            cv2.putText(frame, status_text, (right, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

    frame_count +=1

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(frame, status_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255) if status_text == "Unknown Person" else (0, 255, 0), 2)

    cv2.imshow("Welcome", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()



