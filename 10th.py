import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the input image
image = cv2.imread('/Users/mvssdineshkumar/Desktop/hough.jpeg')
if image is None:
    print("Error: Image not found. Check the file path.")
else:
   
    # Detect edges using Canny
    edges = cv2.Canny(image, 50, 150, apertureSize=3)

    # Copy image to draw lines
    line_image = image.copy()

    # Apply Standard Hough Transform
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 150)

    # Draw detected lines
    if lines is not None:
        for line in lines:
            rho, theta = line[0]
            a = np.cos(theta)
            b = np.sin(theta)
            x0 = a * rho
            y0 = b * rho
            x1 = int(x0 + 1000 * (-b))
            y1 = int(y0 + 1000 * (a))
            x2 = int(x0 - 1000 * (-b))
            y2 = int(y0 - 1000 * (a))
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Display results
    plt.figure(figsize=(10, 6))

    plt.subplot(1, 3, 1)
    plt.title("Original Image")
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title("Canny Edges")
    plt.imshow(edges, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title("Hough Line Transform")
    plt.imshow(cv2.cvtColor(line_image, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.tight_layout()
    plt.show()

