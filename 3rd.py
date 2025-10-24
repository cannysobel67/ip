import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np

# Directly read the image (use correct path)
image = mpimg.imread('/Users/mvssdineshkumar/Downloads/standard_test_images/lena_color_512.tif')

# Remove alpha channel if it exists (RGBA → RGB)
if image.shape[2] == 4:
    image = image[:, :, :3]

# Swap Red and Blue channels
swapped_image = image.copy()
swapped_image[:, :, 0] = image[:, :, 2]  # Red <- Blue
swapped_image[:, :, 2] = image[:, :, 0]  # Blue <- Red

# Display original and swapped images
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(swapped_image)
plt.title("Red & Blue Interchanged")
plt.axis('off')

plt.show()
