import cv2

# laptopCam = cv2.VideoCapture(0)
camLeft = cv2.VideoCapture(1, cv2.CAP_DSHOW)
camRight = cv2.VideoCapture(2, cv2.CAP_DSHOW)

print("Opened cameras")

while(True):

    if not camLeft:
        print("Camera is not available")
        exit()

    ret, frame = camLeft.read()

    cv2.imshow("laptop", frame)

    key = cv2.waitKey(1)

    if key == ord('q'):
        break

# while(True):

#     if not camLeft:
#         print("Camera is not available")
#         exit()

#     ret, frame = camLeft.read()

#     key = cv2.waitKey(0)

#     if key == ord('q'):
#         break

while(True):

    if not camRight:
        print("Camera is not available")
        exit()

    ret, frame = camRight.read()

    cv2.imshow("cam", frame)

    key = cv2.waitKey(1)

    if key == ord('q'):
        break
