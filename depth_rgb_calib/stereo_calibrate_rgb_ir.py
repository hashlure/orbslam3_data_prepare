import cv2
import numpy as np
import json
from pathlib import Path


PAIR_DIR = Path("rgb_ir_pairs")
RGB_CALIB = r"D:\CS231N\orbberc\astra_rgb_calib.opencv.yaml"

PATTERN_SIZE = (10, 7)
SQUARE_SIZE = 0.015
IMAGE_SIZE = (640, 480)


def load_opencv_calib(path):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise RuntimeError(f"Cannot open calibration file: {path}")

    K = fs.getNode("camera_matrix").mat()
    D = fs.getNode("distortion_coefficients").mat()
    fs.release()

    if K is None or D is None:
        raise RuntimeError("Cannot find camera_matrix or distortion_coefficients.")

    return K.astype(np.float64), D.astype(np.float64)


def make_object_points(pattern_size, square_size):
    cols, rows = pattern_size
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= square_size
    return objp


def main():
    K_rgb, D_rgb = load_opencv_calib(RGB_CALIB)

    print("[INFO] Loaded RGB K:")
    print(K_rgb)
    print("[INFO] Loaded RGB D:")
    print(D_rgb.reshape(-1))

    objp = make_object_points(PATTERN_SIZE, SQUARE_SIZE)

    objpoints = []
    imgpoints_rgb = []
    imgpoints_ir = []

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        50,
        0.001,
    )

    rgb_files = sorted(PAIR_DIR.glob("rgb_*.png"))

    for rgb_path in rgb_files:
        idx = rgb_path.stem.split("_")[1]
        ir_path = PAIR_DIR / f"ir_{idx}.png"

        if not ir_path.exists():
            continue

        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        ir = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)

        if rgb is None or ir is None:
            continue

        gray_rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)

        ok_rgb, corners_rgb = cv2.findChessboardCorners(
            gray_rgb,
            PATTERN_SIZE,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        ok_ir, corners_ir = cv2.findChessboardCorners(
            ir,
            PATTERN_SIZE,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        if not ok_rgb or not ok_ir:
            print(f"[REJECT] {rgb_path.name}: rgb={ok_rgb}, ir={ok_ir}")
            continue

        corners_rgb = cv2.cornerSubPix(
            gray_rgb, corners_rgb, (11, 11), (-1, -1), criteria
        )

        corners_ir = cv2.cornerSubPix(
            ir, corners_ir, (11, 11), (-1, -1), criteria
        )

        objpoints.append(objp.copy())
        imgpoints_rgb.append(corners_rgb)
        imgpoints_ir.append(corners_ir)

        print(f"[USE] {rgb_path.name}")

    print(f"[INFO] valid pairs: {len(objpoints)}")

    if len(objpoints) < 15:
        raise RuntimeError("有效 RGB-IR 图片对太少，建议至少 20 对以上。")

    # 1. 标定 IR 相机内参
    ret_ir, K_ir, D_ir, rvecs_ir, tvecs_ir = cv2.calibrateCamera(
        objpoints,
        imgpoints_ir,
        IMAGE_SIZE,
        None,
        None
    )

    print("\n========== IR Calibration ==========")
    print("IR RMS:", ret_ir)
    print("K_ir:")
    print(K_ir)
    print("D_ir:")
    print(D_ir.reshape(-1))

    # 2. stereoCalibrate 求 IR/depth -> RGB 的外参
    flags = cv2.CALIB_FIX_INTRINSIC

    criteria_stereo = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-6,
    )

    # camera1 = IR/depth
    # camera2 = RGB
    ret_stereo, K_ir2, D_ir2, K_rgb2, D_rgb2, R, T, E, F = cv2.stereoCalibrate(
        objpoints,
        imgpoints_ir,
        imgpoints_rgb,
        K_ir,
        D_ir,
        K_rgb,
        D_rgb,
        IMAGE_SIZE,
        flags=flags,
        criteria=criteria_stereo
    )

    print("\n========== Stereo Calibration ==========")
    print("Stereo RMS:", ret_stereo)
    print("R_rgb_from_ir:")
    print(R)
    print("T_rgb_from_ir:")
    print(T.reshape(-1))

    result = {
        "image_width": IMAGE_SIZE[0],
        "image_height": IMAGE_SIZE[1],
        "pattern_size": list(PATTERN_SIZE),
        "square_size": SQUARE_SIZE,
        "ir_rms": float(ret_ir),
        "stereo_rms": float(ret_stereo),
        "K_ir": K_ir.tolist(),
        "D_ir": D_ir.reshape(-1).tolist(),
        "K_rgb": K_rgb.tolist(),
        "D_rgb": D_rgb.reshape(-1).tolist(),
        "R_rgb_from_ir": R.tolist(),
        "T_rgb_from_ir": T.reshape(-1).tolist(),
    }

    Path("rgb_ir_stereo_calib.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print("\n[SAVE] rgb_ir_stereo_calib.json")


if __name__ == "__main__":
    main()