# import cv2
import time
import os
import HandTrackingModule as htm

# wCam, hCam = 640, 480

# cap = cv2.VideoCapture(1)
# cap.set(3, wCam)
# cap.set(4, hCam)

# while True:
#     success, img = cap.read()
#     cv2.imshow("Image", img)
#     cv2.waitKey(1)

import cv2

wCam, hCam = 1080, 720 # 640, 480

cap = cv2.VideoCapture(0)  # thử lại 0 trước, vì 1 thường là camera ngoài
cap.set(3, wCam)
cap.set(4, hCam)


folderPath = "FingerImages"
myList = os.listdir(folderPath)
myList = sorted(os.listdir(folderPath), key=lambda x: int(x.split('.')[0]))
print(myList)
overlayList = []
for imPath in myList:
    full_path = f"{folderPath}/{imPath}"
    image = cv2.imread(full_path)
    if image is None:
        print(f"⚠️ Không đọc được ảnh: {full_path}")
    else:
        overlayList.append(image)

print(f"✅ Đã load {len(overlayList)} ảnh hợp lệ")


if not cap.isOpened():
    print("❌ Không mở được camera.")
    exit()

pTime=0

detector = htm.handDetector(detectionCon=0.75)

tipIds = [4, 8, 12, 16, 20]

while True:
    success, img = cap.read()
    img = detector.findHands(img)
    lmList = detector.findPosition(img, draw=False)
    print (lmList)
    
    if len (lmList) != 0:
        fingers = []
        
        # Thumb
        if lmList[tipIds[0]][1] > lmList[tipIds[0] - 1][1]:
            # print ("Index finger open")
            fingers.append (1)
        else:
            fingers.append (0)
        
        # 4 Fingers
        for id in range(0,5):
            if lmList[tipIds[id]][2] < lmList[tipIds[id] - 2][2]:
                # print ("Index finger open")
                fingers.append (1)
            else:
                fingers.append (0)
                
        # print (fingers)
        totalFingers = fingers.count (1) - 1
        # print (totalFingers)
        
        overlay = cv2.resize(overlayList[totalFingers -1], (200, 200))  # resize ảnh overlay về 200x200
        img[0:200, 0:200] = overlay
        
        cv2.rectangle (img, (20, 225), (170, 425), (0, 255, 0), cv2.FILLED)
        cv2.putText (
            img, str (totalFingers), (45, 375), cv2.FONT_HERSHEY_PLAIN, 
            10, (255, 0, 0), 25
        )
    
    if not success:
        print("❌ Không đọc được frame từ camera.")
        break


    cTime = time.time ()
    fps = 1/(cTime-pTime)
    pTime=cTime

    cv2.putText (
        img, f"FPS: {int(fps)}", 
        (400,70), cv2.FONT_HERSHEY_PLAIN,
        3, (255,0,0), 3
    )
    
    cv2.imshow("Image", img)
    # nhấn phím q để thoát
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()


# import cv2

# # Mở camera mặc định
# cap = cv2.VideoCapture(0)

# if not cap.isOpened():
#     print("❌ Không thể mở camera! Kiểm tra quyền truy cập hoặc kết nối camera.")
#     exit()

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("❌ Không đọc được khung hình từ camera!")
#         break

#     # Hiển thị hình ảnh từ camera
#     cv2.imshow("Camera Test - Nhấn Q để thoát", frame)

#     # Nhấn phím 'q' để thoát
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# # Giải phóng camera và đóng cửa sổ
# cap.release()
# cv2.destroyAllWindows()
