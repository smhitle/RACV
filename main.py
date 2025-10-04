import camera_calibrator
import cv2
import numpy as np
import yolo_model
import time

"""
1. we already have the images and cameras have not moved
- easier to load the parameters and distortion coefficients?
- then use those to go straight to stereoCalibration

2. components of stereo rig moved, have to perform camera calibration again
- delete the photo directories of each camera
- delete the parameters of each camera 

3. we dont have the images, have to perform camera calibration
- initialize photo directories
- initialize parameter file
"""

if __name__ == "__main__":

    camLeft = camera_calibrator.CameraCalibrator(1)
    camLeft.calibrate()

    camRight = camera_calibrator.CameraCalibrator(2) # TODO: either 1 or 2
    camRight.calibrate()

    imgSize = camera_calibrator.CameraCalibrator.imgSize

    print(imgSize)

    print(camera_calibrator.objp.shape)
    print(len(camLeft.imgpoints))
    print(len(camRight.imgpoints))

    # TODO: stereoCalibrate() will return new matrices and coefficients should probably use them

    # perform stereo calibration
    retval, stereoCam1, stereoDist1, stereoCam2, stereoDist2, stereoR, stereoT, E, F = cv2.stereoCalibrate(camLeft.objpoints, camLeft.imgpoints, camRight.imgpoints, camLeft.cameraMatrix, camLeft.distCoeff, camRight.cameraMatrix, camRight.distCoeff, imgSize) # TODO: could use FIX_INTRINSIC here

    R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(stereoCam1, stereoDist1, stereoCam2, stereoDist2, imgSize, stereoR, stereoT)

    map1_L, map2_L = cv2.initUndistortRectifyMap(stereoCam1, stereoDist1, R1, P1, imgSize, cv2.CV_32FC1) # TODO: adjust m1type

    map1_R, map2_R = cv2.initUndistortRectifyMap(stereoCam2, stereoDist2, R2, P2, imgSize, cv2.CV_32FC1) # TODO: adjust m1type

    # map1_L, map2_L = cv2.initUndistortRectifyMap(camLeft.cameraMatrix, camLeft.distCoeff, R1, P1, imgSize, cv2.CV_32FC2) # TODO: adjust m1type

    # map1_R, map2_R = cv2.initUndistortRectifyMap(camRight.cameraMatrix, camRight.distCoeff, R2, P2, imgSize, cv2.CV_32FC2) # TODO: adjust m1type

    retval = None
    X = None
    Y = None

    while not retval:

        leftImage = None
        rightImage = None

        while True:
            # read in the next frame
            ret1, frame1 = camLeft.camera.read()
            ret2, frame2 = camRight.camera.read()

            cv2.imshow("left camera", frame1)
            cv2.imshow("right camera", frame2)

            key = cv2.waitKey(1)

            # capture image
            if key == ord('c'):
                leftImage = frame1
                rightImage = frame2
                break

        print(frame1)
        print(frame2)

        # stereo rectify the images
        # R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(camLeft.cameraMatrix, camLeft.distCoeff, camRight.cameraMatrix, camRight.distCoeff, imgSize, stereoR, stereoT)

        print(f"Left image element type: {leftImage.dtype}\nLeft image shape: {leftImage.shape}")
        print(f"RIght image element type: {rightImage.dtype}\n RIght image shape: {rightImage.shape}")

        # undistort and rectify the images

        rectified_L = cv2.remap(leftImage, map1_L, map2_L, cv2.INTER_NEAREST) # TODO: adjust interpolation

        rectified_R = cv2.remap(rightImage, map1_R, map2_R, cv2.INTER_NEAREST) # TODO: adjust interpolation

        print("Rectifying the images")
        print(f"Left image element type: {rectified_L.dtype}\nLeft image shape: {rectified_L.shape}")
        print(f"RIght image element type: {rectified_R.dtype}\n RIght image shape: {rectified_R.shape}")

        print("Saving rectified images")
        cv2.imwrite("rectified_L.png", rectified_L)
        cv2.imwrite("rectified_R.png", rectified_R)
        # cv2.imshow("rectified_L", rectified_L)
        print(rectified_L)

        # feed the undistorted rectified LEFT image to the YOLO model
        model = yolo_model.YoloModel()

        # X, Y will be in the rectified first/left camera's coordinate system
        retval, X, Y = model.getXYCoordinates(rectified_L)

    # TODO: is this really the right way to do this?

    rectified_L_8bit = cv2.cvtColor(rectified_L, cv2.COLOR_BGR2GRAY)
    rectified_R_8bit = cv2.cvtColor(rectified_R, cv2.COLOR_BGR2GRAY)

    # rectified_L_8bit = (rectified_L/256).astype(np.uint8)
    # rectified_R_8bit = (rectified_R/256).astype(np.uint8)

    print("Converting images to 8 bit single channel")
    print(f"Left image element type: {rectified_L.dtype}\nLeft image shape: {rectified_L.shape}")
    print(f"RIght image element type: {rectified_R.dtype}\n RIght image shape: {rectified_R.shape}")

    # pipe the undistorted rectified images to stereoBM/stereoSGBM
    stereoBM = cv2.StereoBM.create(16, 15) # TODO change parameters if necessary
    disparity_BM = stereoBM.compute(rectified_L_8bit, rectified_R_8bit, disparity=cv2.CV_32F) #.astype(np.float32) / 16.0 # TODO what type are the rectified images? compute() says it takes in 8-bit single channel images

    print("Showing disparity map")
    cv2.imwrite("disparity.png", disparity_BM)
    # cv2.imshow("disparity", disparity_BM)
    print(disparity_BM)

    # stereoSGBM = cv2.StereoSGBM.create() # TODO 

    # ?, note that disparity should be divided by 16 and scaled to float
    threeD = cv2.reprojectImageTo3D(disparity_BM, Q)

    # use the disparity map to estimate the depth

    baseline = 10 # TODO: this was measured in real life, distance between the cameras on the stereo rig

    focal_length = 1 # TODO: unsure if this is the focal length from camera intrinsics or from camera manufacturer

