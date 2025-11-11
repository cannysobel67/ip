import cv2
import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import wiener

img = cv2.imread('', 0)

noise = np.random.normal(0, 25, img.shape).astype(np.uint8)
noisy_img = cv2.add(img, noise)

avg_filter = cv2.blur(noisy_img, (5, 5))

gaussian = cv2.GaussianBlur(noisy_img, (5, 5), 0)

median = cv2.medianBlur(noisy_img, 5)

wiener_restored = wiener(noisy_img)

plt.figure(figsize=(10, 6))

plt.subplot(2, 3, 1)
plt.title("Original Image")
plt.imshow(img, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.title("Noisy Image")
plt.imshow(noisy_img, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.title("Averaging Filter")
plt.imshow(avg_filter, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.title("Gaussian Filter")
plt.imshow(gaussian, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.title("Median Filter")
plt.imshow(median, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 6)
plt.title("Wiener Filter")
plt.imshow(wiener_restored, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()
