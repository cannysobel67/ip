import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image
image = cv2.imread('/Users/mvssdineshkumar/Downloads/standard_test_images/lena_color_512.tif')
if image is None:
    print("Error: Image not found. Check the file path or name.")
else:
    # Add salt-and-pepper noise
    noise = 0.05
    noisy_image = image.copy()
    black = np.random.rand(*image.shape) < noise
    noisy_image[black] = 0
    white = np.random.rand(*image.shape) < noise
    noisy_image[white] = 255

    # Apply filters
    mean = cv2.blur(noisy_image, (5,5))
    median = cv2.medianBlur(noisy_image, 5)
    gaussian = cv2.GaussianBlur(noisy_image, (5,5), 0)

    # Convert images to grayscale for histogram calculation
    noisy_gray = cv2.cvtColor(noisy_image, cv2.COLOR_BGR2GRAY)
    mean_gray = cv2.cvtColor(mean, cv2.COLOR_BGR2GRAY)
    median_gray = cv2.cvtColor(median, cv2.COLOR_BGR2GRAY)
    gaussian_gray = cv2.cvtColor(gaussian, cv2.COLOR_BGR2GRAY)

    # Calculate histograms
    mean_hist = cv2.calcHist([mean_gray], [0], None, [256], [0,256])
    median_hist = cv2.calcHist([median_gray], [0], None, [256], [0,256])
    gaussian_hist = cv2.calcHist([gaussian_gray], [0], None, [256], [0,256])

    # Plot images and histograms
    plt.figure(figsize=(14, 16))

    # Images
    plt.subplot(4,2,1)
    plt.title("Original Image")
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.subplot(4,2,2)
    plt.title("Noisy Image")
    plt.imshow(cv2.cvtColor(noisy_image, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.subplot(4,2,3)
    plt.title("Mean Filtered")
    plt.imshow(cv2.cvtColor(mean, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.subplot(4,2,4)
    plt.title("Median Filtered")
    plt.imshow(cv2.cvtColor(median, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.subplot(4,2,5)
    plt.title("Gaussian Filtered")
    plt.imshow(cv2.cvtColor(gaussian, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    # Histograms
    plt.subplot(4,2,6)
    plt.title("Histogram of Mean Filtered")
    plt.plot(mean_hist, color='blue')
    plt.xlim([0,256])

    plt.subplot(4,2,7)
    plt.title("Histogram of Median Filtered")
    plt.plot(median_hist, color='green')
    plt.xlim([0,256])

    plt.subplot(4,2,8)
    plt.title("Histogram of Gaussian Filtered")
    plt.plot(gaussian_hist, color='red')
    plt.xlim([0,256])

    plt.tight_layout()
    plt.show()
