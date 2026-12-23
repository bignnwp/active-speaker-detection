import cv2
import os

folder = "data/asd/dev/input/clips"
files = [f for f in os.listdir(folder) if f.endswith(".mp4")]
path = os.path.join(folder, files[0])

cap = cv2.VideoCapture(path)
print("Файл:", files[0])
print("Открыт:", cap.isOpened())
print("FPS:", cap.get(cv2.CAP_PROP_FPS))
print("Кадров:", cap.get(cv2.CAP_PROP_FRAME_COUNT))
print("Размер:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x",
      int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

for i in [0, 6, 12, 30, 60]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, frame = cap.read()
    print("Кадр", i, "прочитан:", ok,
          "форма:", frame.shape if ok else None)

cap.release()
