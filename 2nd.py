import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('', 0)

lower, upper = 100, 180

sliced_image = np.where((image >= lower) & (image <= upper), 255, 0)

sliced_image2 = np.where((image >= lower) & (image <= upper), 255, image)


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
