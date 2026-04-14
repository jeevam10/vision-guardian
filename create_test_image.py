"""
Create a simple test image with some objects for VisionGuardian testing
"""

import cv2
import numpy as np

# Create a 640x480 RGB image
img = np.zeros((480, 640, 3), dtype=np.uint8)

# Draw some simple shapes that might be detected as objects
# Rectangle (could be detected as book, box, etc.)
cv2.rectangle(img, (100, 100), (200, 150), (255, 255, 255), -1)

# Circle (could be detected as ball, etc.)
cv2.circle(img, (400, 200), 50, (0, 255, 0), -1)

# Triangle (might not be detected, but good for testing)
pts = np.array([[300, 300], [250, 400], [350, 400]], np.int32)
cv2.fillPoly(img, [pts], (0, 0, 255))

# Add some text for testing
cv2.putText(img, "Test Objects", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

# Save the test image
cv2.imwrite('test_image.jpg', img)
print("Test image created: test_image.jpg")
