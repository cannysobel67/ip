import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read images
im1 = cv2.imread('/Users/mvssdineshkumar/Downloads/standard_test_images/lena_color_512.tif')
im2 = cv2.imread('/Users/mvssdineshkumar/Downloads/standard_test_images/mandril_color.tif')

# Bitwise operations
b1 = cv2.bitwise_and(im1, im2)
b2 = cv2.bitwise_or(im1, im2)
b3 = cv2.bitwise_xor(im1, im2)
b4 = cv2.bitwise_not(im1)
b5 = cv2.bitwise_not(im2)

# Plot all images using Matplotlib
plt.figure(figsize=(14,8))

plt.subplot(2,3,1)
plt.imshow(b1)
plt.title("AND")
plt.axis('off')

plt.subplot(2,3,2)
plt.imshow(b2)
plt.title("OR")
plt.axis('off')

plt.subplot(2,3,3)
plt.imshow(b3)
plt.title("XOR")
plt.axis('off')

plt.subplot(2,3,4)
plt.imshow(b4)
plt.title("NOT im1")
plt.axis('off')

plt.subplot(2,3,5)
plt.imshow(b5)
plt.title("NOT im2")
plt.axis('off')

plt.tight_layout()
plt.show()
