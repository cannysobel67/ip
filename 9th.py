import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
image = cv2.imread('/Users/mvssdineshkumar/Downloads/standard_test_images/lena_color_512.tif', 0)

# Check if image is loaded
if image is None:
    print("Error: Image not found.")
else:
    # Add Gaussian noise for demonstration
    row, col = image.shape
    mean = 0
    sigma = 20
    gauss = np.random.normal(mean, sigma, (row, col))
    noisy_image = np.clip(image + gauss, 0, 255).astype(np.uint8)

    # Fourier Transform
    f = np.fft.fft2(noisy_image)
    fshift = np.fft.fftshift(f)

    # Create LPF and HPF masks
    crow, ccol = row//2 , col//2
    radius = 30  # cutoff frequency

    mask_lpf = np.zeros((row, col), np.uint8)
    mask_hpf = np.ones((row, col), np.uint8)
    y, x = np.ogrid[:row, :col]
    mask_area = (x - ccol)**2 + (y - crow)**2 <= radius**2
    mask_lpf[mask_area] = 1
    mask_hpf[mask_area] = 0

    # Apply LPF
    fshift_lpf = fshift * mask_lpf
    img_lpf = np.fft.ifft2(np.fft.ifftshift(fshift_lpf)).real
    img_lpf = np.clip(img_lpf, 0, 255).astype(np.uint8)

    # Apply HPF
    fshift_hpf = fshift * mask_hpf
    img_hpf = np.fft.ifft2(np.fft.ifftshift(fshift_hpf)).real
    img_hpf = np.clip(img_hpf, 0, 255).astype(np.uint8)

    # Display results
    plt.figure(figsize=(10,8))
    plt.subplot(2,2,1)
    plt.imshow(noisy_image, cmap='gray')
    plt.title("Noisy Image")
    plt.axis('off')

    plt.subplot(2,2,2)
    plt.imshow(img_lpf, cmap='gray')
    plt.title("Low-Pass Filtered Image")
    plt.axis('off')

    plt.subplot(2,2,3)
    plt.imshow(img_hpf, cmap='gray')
    plt.title("High-Pass Filtered Image")
    plt.axis('off')

    plt.subplot(2,2,4)
    plt.imshow(image, cmap='gray')
    plt.title("Original Image")
    plt.axis('off')

    plt.tight_layout()
    plt.show()
