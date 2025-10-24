import cv2
import matplotlib.pyplot as plt
# Read image in grayscale
image = cv2.imread('/Users/mvssdineshkumar/Downloads/standard_test_images/lena_color_512.tif', 0)
# Check if image is loaded
if image is None:
    print("Error: Image not found.")
else:
    # Original histogram
    hist_original = cv2.calcHist([image], [0], None, [256], [0,256])
    # Histogram Equalization
    equalized_image = cv2.equalizeHist(image)
    # Equalized histogram
    hist_equalized = cv2.calcHist([equalized_image], [0], None, [256], [0,256])
    # Display images and histograms
    plt.figure(figsize=(12,6))
    plt.subplot(2,2,1)
    plt.imshow(image, cmap='gray')
    plt.title("Original Image")
    plt.axis('off')
    plt.subplot(2,2,2)
    plt.plot(hist_original, color='black')
    plt.title("Histogram of Original Image")
    plt.subplot(2,2,3)
    plt.imshow(equalized_image, cmap='gray')
    plt.title("Histogram Equalized Image")
    plt.axis('off')
    plt.subplot(2,2,4)
    plt.plot(hist_equalized, color='black')
    plt.title("Histogram of Equalized Image")
    plt.tight_layout()
    plt.show()
