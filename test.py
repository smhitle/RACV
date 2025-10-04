import yolo_model
import cv2
import os

IMG_PATH = 'yolo/img.png'

# TODO: check if an image already exists

if os.path.exists(IMG_PATH):
    
    # load the existing image
    img = cv2.imread(IMG_PATH)

    # perform object detection
    model = yolo_model.YoloModel()
    model.getXYCoordinates(img) 

else:
    videoCapture = cv2.VideoCapture(0)

    if not videoCapture.isOpened():
            print("Unable to open camera")
            exit()

    while True:

        # read in the next frame
        ret, frame = videoCapture.read()

        if not ret:
            print("Unsuccessful")
            break

        # frame = cv2.flip(frame, 1)
        cv2.imshow("noob", frame)

        key = cv2.waitKey(1)

        if key == ord('c'):

            print(cv2.imwrite("yolo/img.png", frame))

            break
        elif key == ord('q'):
            exit()
