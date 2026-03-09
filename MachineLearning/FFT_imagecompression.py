import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv
# Load and preprocess grayscale image
image= cv.imread("original.jpg")
image=cv.cvtColor(image,cv.COLOR_BGR2GRAY)

# Apply 2D FFT
fft_image = np.fft.fft2(image)
fft_shifted = np.fft.fftshift(fft_image)

# Zero out small magnitude coefficients (compression)
magnitude = np.abs(fft_shifted)
threshold = np.percentile(magnitude, 90) 
compressed_fft = np.where(magnitude > threshold, fft_shifted, 0)

# Inverse FFT to reconstruct image
ifft_shifted = np.fft.ifftshift(compressed_fft)
reconstructed = np.fft.ifft2(ifft_shifted).real
# reconstructed = cv.GaussianBlur(reconstructed, (9,9), sigmaX=2)
# reconstructed = cv.blur(reconstructed, (5,5))
cv.imwrite("compressed.jpg",reconstructed)

# Display results
plt.figure(figsize=(12, 6))
plt.subplot(131)
plt.imshow(image, cmap='gray')
plt.title("Original Image")
plt.axis('off')

plt.subplot(132)
plt.imshow(np.log(1 + np.abs(fft_shifted)), cmap='gray')
plt.title("FFT Magnitude Spectrum")
plt.axis('off')

plt.subplot(133)
plt.imshow(reconstructed, cmap='gray')
plt.title("Reconstructed (Compressed)")
plt.axis('off')

plt.tight_layout()
plt.show()
