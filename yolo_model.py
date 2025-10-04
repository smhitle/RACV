import cv2
import numpy as np
import ultralytics

from ultralytics import YOLO

class YoloModel:
    
    def __init__(self):
        self.model = YOLO('trained_model/my_model.pt')

    def getXYCoordinates(self, image):

        results = self.model(image)

        for result in results:

            result.show()

            # TODO: somehow check if no cubes have been detected

            boxes = result.boxes

            # TODO: for now just handle one cube, but might add support for multiple cubes
            for box in boxes:

                # print(box) # TODO: could return this and redraw the bounding box for the cube that got its depth estimated

                if self.model.names[int(box.cls)] == "cube":

                    dim = box.xywh[0]

                    center_x = dim[0]
                    center_y = dim[1]

                    return True, int(center_x), int(center_y)
            
            return False, 0, 0

    
