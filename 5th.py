import cv2
import matplotlib.pyplot as plt
# Read image in color (BGR format)
image = cv2.imread('/Users/mvssdineshkumar/Downloads/standard_test_images/lena_color_512.tif')
# Check if image is loaded
if image is None:
    print("Error: Image not found.")
else:
    # Convert BGR to RGB for matplotlib display
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # Convert BGR to HSV
    image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Convert BGR to YCrCb
    image_ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    # Display original and converted images
    plt.figure(figsize=(12,6))
    plt.subplot(1,3,1)
    plt.imshow(image_rgb)
    plt.title("RGB Image")
    plt.axis('off')
    plt.subplot(1,3,2)
    plt.imshow(image_hsv)
    plt.title("HSV Image")
    plt.axis('off')
    plt.subplot(1,3,3)
    plt.imshow(image_ycrcb)
    plt.title("YCrCb Image")
    plt.axis('off')
    plt.tight_layout()
    plt.show()
