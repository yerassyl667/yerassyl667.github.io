
import cv2
import numpy as np
from pathlib import Path

# Camera settings
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Camera not found!")

# Face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    cap.release()
    raise RuntimeError("Face detector not loaded!")

# Folder for saved images
save_dir = Path("results")
save_dir.mkdir(exist_ok=True)

mode = 1

names = {
    1: "Original Image",
    2: "Grayscale",
    3: "Gaussian Blur",
    4: "Edge Detection",
    5: "Face Detection",
    6: "Mustache Filter",
    7: "Heart Filter",
    8: "Sunglasses Filter",
    9: "Cat Filter"
}

WINDOW = "Assignment 4 - Image Processing"


# -----------------------------
# AR FILTER FUNCTIONS
# -----------------------------

def draw_heart(img, cx, cy, size):
    s = max(5, size)
    color = (180, 80, 255)

    cv2.circle(
        img, (cx - s // 2, cy),
        s // 2, color, -1
    )

    cv2.circle(
        img, (cx + s // 2, cy),
        s // 2, color, -1
    )

    pts = np.array([
        [cx - s, cy],
        [cx + s, cy],
        [cx, cy + int(s * 1.4)]
    ], dtype=np.int32)

    cv2.fillPoly(img, [pts], color)


def draw_mustache(img, x, y, w, h):
    cx = x + w // 2
    cy = y + int(h * 0.70)
    s = max(8, w // 5)

    left = np.array([
        [cx, cy],
        [cx - s, cy - s // 3],
        [cx - 2 * s, cy],
        [cx - s, cy + s // 2],
        [cx, cy]
    ], dtype=np.int32)

    right = np.array([
        [cx, cy],
        [cx + s, cy - s // 3],
        [cx + 2 * s, cy],
        [cx + s, cy + s // 2],
        [cx, cy]
    ], dtype=np.int32)

    cv2.fillPoly(img, [left, right], (20, 20, 20))


def draw_sunglasses(img, x, y, w, h):
    cy = y + int(h * 0.38)

    lens_w = int(w * 0.38)
    lens_h = int(h * 0.22)
    gap = int(w * 0.04)

    center_x = x + w // 2

    left_x = center_x - gap // 2 - lens_w
    right_x = center_x + gap // 2

    for lx in [left_x, right_x]:
        cv2.rectangle(
            img,
            (lx, cy - lens_h // 2),
            (lx + lens_w, cy + lens_h // 2),
            (10, 10, 10),
            -1
        )

        cv2.rectangle(
            img,
            (lx, cy - lens_h // 2),
            (lx + lens_w, cy + lens_h // 2),
            (45, 45, 45),
            max(2, w // 45)
        )

        cv2.line(
            img,
            (lx + lens_w // 6, cy - lens_h // 3),
            (lx + lens_w // 3, cy - lens_h // 3),
            (120, 120, 120),
            max(1, w // 100)
        )

    cv2.line(
        img,
        (left_x + lens_w, cy),
        (right_x, cy),
        (20, 20, 20),
        max(3, w // 30)
    )

    cv2.line(
        img,
        (left_x, cy),
        (x, cy - int(h * 0.03)),
        (20, 20, 20),
        max(2, w // 40)
    )

    cv2.line(
        img,
        (right_x + lens_w, cy),
        (x + w, cy - int(h * 0.03)),
        (20, 20, 20),
        max(2, w // 40)
    )


def draw_cat(img, x, y, w, h):
    color = (170, 100, 255)

    # Cat ears
    for side in [0, 1]:
        cx = x + int(
            w * (0.20 if side == 0 else 0.80)
        )

        top = y - int(h * 0.28)

        pts = np.array([
            [cx - int(w * 0.17), y + int(h * 0.08)],
            [cx, top],
            [cx + int(w * 0.17), y + int(h * 0.08)]
        ], dtype=np.int32)

        cv2.fillPoly(img, [pts], color)

    # Cat nose
    nx = x + w // 2
    ny = y + int(h * 0.67)

    nose = np.array([
        [nx - 9, ny],
        [nx + 9, ny],
        [nx, ny + 10]
    ], dtype=np.int32)

    cv2.fillPoly(img, [nose], color)

    # Whiskers
    for direction in [-1, 1]:
        start_x = nx + direction * int(w * 0.12)

        for offset in [-12, 0, 12]:
            cv2.line(
                img,
                (start_x, ny + 15),
                (
                    nx + direction * int(w * 0.45),
                    ny + 15 + offset
                ),
                (245, 245, 245),
                2
            )


# -----------------------------
# WINDOW AND CONTROLS
# -----------------------------

cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)


def on_mode_change(value):
    global mode
    mode = max(1, min(9, value))


cv2.createTrackbar(
    "Mode",
    WINDOW,
    mode,
    9,
    on_mode_change
)

print("=== IMAGE PROCESSING & AR FILTERS ===")

for number, name in names.items():
    print(f"{number} - {name}")

print("S - Save Image")
print("Q or ESC - Quit")
print("LEFT / RIGHT - Change Mode")
print("You can also use the Mode slider.")


# -----------------------------
# MAIN LOOP
# -----------------------------

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame")
            break

        # Mirror camera image
        frame = cv2.flip(frame, 1)

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        result = frame.copy()

        # Image processing
        if mode == 2:
            result = cv2.cvtColor(
                gray,
                cv2.COLOR_GRAY2BGR
            )

        elif mode == 3:
            result = cv2.GaussianBlur(
                frame,
                (15, 15),
                0
            )

        elif mode == 4:
            edges = cv2.Canny(
                gray,
                100,
                200
            )

            result = cv2.cvtColor(
                edges,
                cv2.COLOR_GRAY2BGR
            )

        elif mode >= 5:
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(50, 50)
            )

            for (x, y, w, h) in faces:

                if mode == 5:
                    cv2.rectangle(
                        result,
                        (x, y),
                        (x + w, y + h),
                        (0, 255, 0),
                        2
                    )

                elif mode == 6:
                    draw_mustache(
                        result, x, y, w, h
                    )

                elif mode == 7:
                    draw_heart(
                        result,
                        x + w // 2,
                        y - int(h * 0.25),
                        max(8, w // 6)
                    )

                elif mode == 8:
                    draw_sunglasses(
                        result, x, y, w, h
                    )

                elif mode == 9:
                    draw_cat(
                        result, x, y, w, h
                    )

        # Save clean image without title
        clean_result = result.copy()

        # Display mode name
        cv2.putText(
            result,
            names[mode],
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow(WINDOW, result)

        # Read keyboard input
        key = cv2.waitKeyEx(30)

        if key != -1:
            print("Pressed key:", key)

        # Number keys
        if ord('1') <= key <= ord('9'):
            mode = key - ord('0')
            cv2.setTrackbarPos(
                "Mode", WINDOW, mode
            )

        # Numpad numbers on Windows
        elif 0x60 + 1 <= key <= 0x60 + 9:
            mode = key - 0x60
            cv2.setTrackbarPos(
                "Mode", WINDOW, mode
            )

        # Right arrow
        elif key in [2555904, 83]:
            mode = min(9, mode + 1)
            cv2.setTrackbarPos(
                "Mode", WINDOW, mode
            )

        # Left arrow
        elif key in [2424832, 81]:
            mode = max(1, mode - 1)
            cv2.setTrackbarPos(
                "Mode", WINDOW, mode
            )

        # Save image
        elif key in [ord('s'), ord('S')]:
            filename = (
                save_dir /
                f"result_mode_{mode}.png"
            )

            if cv2.imwrite(
                str(filename),
                clean_result
            ):
                print("Saved:", filename)
            else:
                print("Could not save image")

        # Quit
        elif key in [ord('q'), ord('Q'), 27]:
            break

        # Stop if window was closed
        if cv2.getWindowProperty(
            WINDOW,
            cv2.WND_PROP_VISIBLE
        ) < 1:
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
