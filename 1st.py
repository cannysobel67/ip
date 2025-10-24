import cv2
import numpy as np

image = cv2.imread('/Users/mvssdineshkumar/Downloads/standard_test_images/lena_color_512.tif')

if image is None:
    print("Error: Image not found. Check the file path or name.")
else:
    cv2.imshow("Original Image", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("Image Shape (rows, cols, channels):", image.shape)
    print("Image Size (total pixels):", image.size)
    print("Image Data Type:", image.dtype)
    print("Image Height:", image.shape[0])
    print("Image Width:", image.shape[1])
    print("Number of Channels:", image.shape[2])
    print("Maximum Pixel Value:", np.max(image))
    print("Minimum Pixel Value:", np.min(image))
