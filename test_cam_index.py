import cv2
import numpy as np
import platform


def open_camera(index, width=640, height=480, fps=30):
    """
    Windows 下优先用 CAP_DSHOW，避免部分相机打开很慢或黑屏。
    其他系统用 CAP_ANY。
    """
    system = platform.system().lower()

    if "windows" in system:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    # 读几帧，让相机预热
    ok = False
    frame = None
    for _ in range(10):
        ok, frame = cap.read()
        if ok and frame is not None:
            break

    if not ok or frame is None:
        cap.release()
        return None

    return cap


def make_grid(frames, cell_w=320, cell_h=240, cols=2):
    """
    把多个相机画面拼成网格显示。
    """
    if len(frames) == 0:
        return None

    rows = int(np.ceil(len(frames) / cols))
    grid = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)

    for i, (idx, frame) in enumerate(frames):
        r = i // cols
        c = i % cols

        resized = cv2.resize(frame, (cell_w, cell_h))

        cv2.putText(
            resized,
            f"Camera index: {idx}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        y0 = r * cell_h
        x0 = c * cell_w
        grid[y0:y0 + cell_h, x0:x0 + cell_w] = resized

    return grid


def main():
    max_index = 10
    width, height, fps = 640, 480, 30

    print("[INFO] Scanning camera indices...")
    print("[INFO] If you are on Windows, this script uses CAP_DSHOW first.")

    cameras = []

    for idx in range(max_index + 1):
        print(f"[TRY] Camera index {idx} ...")
        cap = open_camera(idx, width, height, fps)

        if cap is not None:
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = cap.get(cv2.CAP_PROP_FPS)

            print(f"[OK] index={idx}, resolution={actual_w}x{actual_h}, fps={actual_fps}")
            cameras.append((idx, cap))
        else:
            print(f"[NO] index={idx}")

    if len(cameras) == 0:
        print("[ERROR] No camera opened. Check USB connection, driver, or try another backend.")
        return

    print("\n[RESULT] Available camera indices:")
    for idx, _ in cameras:
        print(f"  camera index = {idx}")

    print("\n[USAGE]")
    print("  q / ESC : quit")
    print("  s       : save one frame from each opened camera")
    print("Look at the displayed windows and remember the index of Astra Pro RGB.\n")

    while True:
        frames = []

        for idx, cap in cameras:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            frames.append((idx, frame))

        if len(frames) == 0:
            print("[WARN] No frames read.")
            break

        grid = make_grid(frames, cell_w=320, cell_h=240, cols=2)

        cv2.imshow("Camera index test", grid)

        key = cv2.waitKey(1) & 0xFF

        if key in [27, ord("q")]:
            break

        if key == ord("s"):
            for idx, frame in frames:
                name = f"camera_{idx}_test.png"
                cv2.imwrite(name, frame)
                print(f"[SAVE] {name}")

    for _, cap in cameras:
        cap.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()