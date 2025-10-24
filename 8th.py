import cv2
import matplotlib.pyplot as plt

# Read the image in grayscale
image = cv2.imread('/Users/mvssdineshkumar/Downloads/standard_test_images/lena_color_512.tif', 0)

# Check if image is loaded
if image is None:
    print("Error: Image not found.")
else:
    # Canny Edge Detection
    edges_canny = cv2.Canny(image, 100, 200)

    # Sobel Edge Detection
    sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)  # Horizontal edges
    sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)  # Vertical edges
    edges_sobel = cv2.magnitude(sobel_x, sobel_y)  # Combine X and Y edges

    # Convert Sobel edges to uint8 for display
    edges_sobel = cv2.convertScaleAbs(edges_sobel)

    # Display images
    plt.figure(figsize=(10,4))
   
    plt.subplot(1,3,1)
    plt.imshow(image, cmap='gray')
    plt.title("Original Image")
    plt.axis('off')

    plt.subplot(1,3,2)
    plt.imshow(edges_canny, cmap='gray')
    plt.title("Canny Edge Detection")
    plt.axis('off')

    plt.subplot(1,3,3)
    plt.imshow(edges_sobel, cmap='gray')
    plt.title("Sobel Edge Detection")
    plt.axis('off')

    plt.tight_layout()
    plt.show()
