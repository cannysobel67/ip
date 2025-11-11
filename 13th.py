import cv2
import numpy as np
from matplotlib import pyplot as plt
img = cv2.imread('/Users/mvssdineshkumar/Desktop/ipi.png', 0)
if img is None:
    print("Error: Image not found! Please check the path.")
    exit()

_, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

kernel = np.ones((3, 3), np.uint8)

eroded = cv2.erode(binary, kernel, iterations=1)

dilated = cv2.dilate(binary, kernel, iterations=1)

skeleton = np.zeros(binary.shape, np.uint8)
temp = np.zeros(binary.shape, np.uint8)
img_temp = binary.copy()

while True:
    eroded_temp = cv2.erode(img_temp, kernel)
    temp = cv2.dilate(eroded_temp, kernel)
    temp = cv2.subtract(img_temp, temp)
    skeleton = cv2.bitwise_or(skeleton, temp)
    img_temp = eroded_temp.copy()
    if cv2.countNonZero(img_temp) == 0:
        break

plt.figure(figsize=(12, 6))

plt.subplot(2, 2, 1)
plt.title("Original Image")
plt.imshow(binary, cmap='gray')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.title("Erosion")
plt.imshow(eroded, cmap='gray')
plt.axis('off')

plt.subplot(2, 2, 3)
plt.title("Dilation")
plt.imshow(dilated, cmap='gray')
plt.axis('off')

plt.subplot(2, 2, 4)
plt.title("Skeleton")
plt.imshow(skeleton, cmap='gray')
plt.axis('off')

plt.show()

