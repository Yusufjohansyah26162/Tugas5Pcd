import cv2
import numpy as np
import matplotlib.pyplot as plt

# === 1. Baca citra ===
img = cv2.imread("foto_papantulis.jpg")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# === 2. Rotasi citra 30° dan perbesar 1.2x ===
(h, w) = img.shape[:2]
center = (w // 2, h // 2)
M_rotate = cv2.getRotationMatrix2D(center, 30, 1.2)
rotated = cv2.warpAffine(img_rgb, M_rotate, (w, h))

# === 3. Flipping horizontal ===
flipped = cv2.flip(rotated, 1)

# === 4. Transformasi perspektif agar papan tulis tampak lurus ===
src_points = np.float32([
    [230, 320],   # kiri atas
    [760, 310],   # kanan atas
    [780, 600],   # kanan bawah
    [210, 610]    # kiri bawah
])

dst_points = np.float32([
    [0, 0],
    [700, 0],
    [700, 400],
    [0, 400]
])

M_perspective = cv2.getPerspectiveTransform(src_points, dst_points)
warped = cv2.warpPerspective(img_rgb, M_perspective, (700, 400))

# === 5. Tampilkan hasil ===
titles = ['Original', 'Rotated (30° + Zoom 1.2x)', 'Flipped Horizontal', 'Perspective Corrected']
images = [img_rgb, rotated, flipped, warped]

plt.figure(figsize=(12, 8))
for i in range(4):
    plt.subplot(2, 2, i+1)
    plt.imshow(images[i])
    plt.title(titles[i])
    plt.axis('off')
plt.tight_layout()
plt.show()
