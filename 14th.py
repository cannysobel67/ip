import cv2
import numpy as np
from scipy.signal import wiener
from matplotlib import pyplot as plt

img = cv2.imread('/Users/mvssdineshkumar/Desktop/ipi.png', 0)


if img is None:
    print("Error: Image not found! Please check the path.")
    exit()

noisy_img = img + 30 * np.random.randn(*img.shape)
noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)

filtered_img = wiener(noisy_img, (5, 5))


filtered_img = np.uint8(np.clip(filtered_img, 0, 255))


plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title("Noisy Image")
plt.imshow(noisy_img, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title("After Adaptive Wiener Filter")
plt.imshow(filtered_img, cmap='gray')
plt.axis('off')

plt.show()