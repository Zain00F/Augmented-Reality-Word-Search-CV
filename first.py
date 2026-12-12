import cv2 as cv
# import numpy as np
import os

def load_image(image_name):
    image_path = os.path.join("imgs", image_name)
    img = cv.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image at {image_path}")
    return img
def process_image(image):
    gray_image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    blurred_image = cv.GaussianBlur(gray_image, (5, 5), 0)
    edges = cv.Canny(blurred_image, 50, 150)
    
    return edges

if __name__ == "__main__":
    img = load_image("1.png")
    rows, cols, _ = img.shape
    img = cv.resize(img, (cols//3, rows//3))
    cv.imshow("original image",img)
    key_code = cv.waitKey(0)
    cv.destroyAllWindows()  
