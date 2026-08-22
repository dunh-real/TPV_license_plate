from imutils import perspective
import cv2

# crop number plate usesd by bird's eyes view transformation
image_original = cv2.imread('image_path')
pts = None
LpRegion = perspective.four_point_transform(image_original, pts)