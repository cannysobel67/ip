import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
image = cv2.imread('/Users/mvssdineshkumar/Downloads/standard_test_images/lena_color_512.tif', 0)

# Define intensity range to highlight (for example: 100 to 180)
lower, upper = 100, 180

# Method 1: Highlight range with white (255) and keep others dark (0)
sliced_image = np.where((image >= lower) & (image <= upper), 255, 0)

# Method 2: Highlight range and keep background same
sliced_image2 = np.where((image >= lower) & (image <= upper), 255, image)

# Display results
plt.figure(figsize=(10,4))
plt.subplot(1,3,1)
plt.title("Original Image")
plt.imshow(image, cmap='gray')

plt.subplot(1,3,2)
plt.title("Binary Intensity Slicing")
plt.imshow(sliced_image, cmap='gray')

plt.subplot(1,3,3)
plt.title("Enhanced Intensity Slicing")
plt.imshow(sliced_image2, cmap='gray')

plt.show()
