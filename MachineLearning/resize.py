import cv2
import numpy as np

def resize_image_nn(src, dst_w, dst_h):
    """
    Nearest-neighbor resize function similar to your C++ version.
    Parameters:
        src (np.ndarray): Source image array of shape (H, W, C)
        dst_w (int): Target width
        dst_h (int): Target height
    Returns:
        np.ndarray: Resized image of shape (dst_h, dst_w, C)
    """
    src_h, src_w, cha = src.shape
    dst = np.zeros((dst_h, dst_w, cha), dtype=src.dtype)
    
    x_ratio = src_w / dst_w
    y_ratio = src_h / dst_h
    
    for y in range(dst_h):
        for x in range(dst_w):
            src_x = min(int(x * x_ratio), src_w - 1)
            src_y = min(int(y * y_ratio), src_h - 1)
            
            for c in range(cha):
                dst[y, x, c] = src[src_y, src_x, c]
    
    return dst

# Read an image using OpenCV
image_path = 'pic.png'
img = cv2.imread(image_path)  # shape (H, W, 3), BGR format by default

# Resize using custom nearest-neighbor
resized_img = resize_image_nn(img, 200, 200)  # for MobileNet input size 96x96

# Show original and resized images
cv2.imshow('Original', img)
cv2.imshow('Resized', resized_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
