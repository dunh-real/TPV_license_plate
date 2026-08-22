import cv2
from detect_service import LpRegion
from skimage.filters import threshold_local
import imutils
import measure
import numpy as np

def convert2Square(image):
    return None

V = cv2.split(cv2.cvtColor(LpRegion, cv2.COLOR_BGR2HSV))[2]
T = threshold_local(V, 15, offset = 10, method = "gaussian")
thresh =  (V > T).astype("uint8") * 255

# convert black pixel of digits to white pixel
thresh = cv2.bitwise_not(thresh)
cv2.imwrite("step2_2.png", thresh)
thresh = imutils.resize(thresh, width = 400)
thresh = cv2.medianBlur(thresh, 5)

# connected components analysis
labels = measure.label(thresh, connectivity = 2, background = 0)
candidates = []

# loop over the unique components
for label in np.unique(labels):
    # if this is the background label, ignore it
    if label == 0:
        continue
    
    # init mask to store the location of the character candidates
    mask = np.zeros(thresh.shape, dtype = "uint8")
    mask[labels == label] = 255
    
    # find contours from mask
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) > 0:
        contour = max(contours, key = cv2.contourArea)
        (x, y, w, h) = cv2.boundingRect(contour)
        
        # rule to determine characters
        aspectRatio = w / float(h)
        solidity = cv2.contourArea(contour) / float(w * h)
        heightRatio = h / float(LpRegion.shape[0])
        
        if 0.1 < aspectRatio < 1.0 and solidity > 0.1 and 0.35 < heightRatio < 2.0:
            # extract characters
            candidate = np.array(mask[y:y + h, x:x + w])
            square_candidate = convert2Square(candidate)
            square_candidate = cv2.resize(square_candidate, (28, 28), cv2.INTER_AREA)
            square_candidate = square_candidate.reshape((28, 28, 1))
            candidates.append((square_candidate, (y, x)))
