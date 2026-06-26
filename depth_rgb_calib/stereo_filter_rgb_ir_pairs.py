import cv2
import numpy as np
import json
import shutil
from pathlib import Path


# =========================
# 参数区
# =========================
PAIR_DIR = Path(r"D:\CS231N\orbberc\depth_rgb_calib\rgb_ir_pairs")
RGB_CALIB = r"D:\CS231N\orbberc\astra_rgb_calib.opencv.yaml"

OUT_DIR = Path(r"D:\CS231N\orbberc\depth_rgb_calib\rgb_ir_pairs_filtered")

PATTERN_SIZE = (10, 7)      # 内角点数量
SQUARE_SIZE = 0.015         # 15 mm
IMAGE_SIZE = (640, 480)

# 先用 1.0；如果筛完还很多，可以再改成 0.8 或 0.6
MAX_PAIR_ERROR = 1.0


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
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    K_rgb, D_rgb = load_opencv_calib(RGB_CALIB)

    objp = make_object_points(PATTERN_SIZE, SQUARE_SIZE)

    objpoints = []
    imgpoints_rgb = []
    imgpoints_ir = []
    used_pairs = []

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        50,
        0.001,
    )

    rgb_files = sorted(PAIR_DIR.glob("rgb_*.png"))

    print("[INFO] PAIR_DIR =", PAIR_DIR.resolve())
    print("[INFO] found rgb files:", len(rgb_files))

    for rgb_path in rgb_files:
        # 跳过 unchecked 文件，正式标定不要用强制保存的
        if "unchecked" in rgb_path.name:
            continue

        idx = rgb_path.stem.split("_")[1]
        ir_path = PAIR_DIR / f"ir_{idx}.png"

        if not ir_path.exists():
            print(f"[MISS] {rgb_path.name} has no matching {ir_path.name}")
            continue

        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        ir = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)

        if rgb is None or ir is None:
            print(f"[BAD READ] {rgb_path.name}, {ir_path.name}")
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
            print(f"[REJECT DETECT] {rgb_path.name}: rgb={ok_rgb}, ir={ok_ir}")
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
        used_pairs.append((rgb_path, ir_path))

        print(f"[USE DETECT] {rgb_path.name}")

    print("\n[INFO] valid detected pairs:", len(objpoints))

    if len(objpoints) < 15:
        raise RuntimeError("有效 RGB-IR 图片对太少，建议至少 20 对以上。")

    # =========================
    # 1. 标定 IR 内参
    # =========================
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

    # =========================
    # 2. stereoCalibrateExtended
    # camera1 = IR/depth
    # camera2 = RGB
    # R,T 表示：p_rgb = R * p_ir + T
    # =========================
    flags = cv2.CALIB_FIX_INTRINSIC

    criteria_stereo = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-6,
    )

    try:
        ret_stereo, K_ir2, D_ir2, K_rgb2, D_rgb2, R, T, E, F, rvecs, tvecs, per_view_errors = cv2.stereoCalibrateExtended(
            objpoints,
            imgpoints_ir,
            imgpoints_rgb,
            K_ir,
            D_ir,
            K_rgb,
            D_rgb,
            IMAGE_SIZE,
            None,
            None,
            flags=flags,
            criteria=criteria_stereo
        )
    except Exception as e:
        print("[ERROR] stereoCalibrateExtended failed:")
        print(e)
        print("你的 OpenCV 版本可能不支持 stereoCalibrateExtended。")
        return

    print("\n========== Stereo Calibration ==========")
    print("Stereo RMS:", ret_stereo)
    print("R_rgb_from_ir:")
    print(R)
    print("T_rgb_from_ir:")
    print(T.reshape(-1))

    per_view_errors = np.array(per_view_errors).reshape(-1)

    print("\n========== Per Pair Errors ==========")

    records = []
    for i, ((rgb_path, ir_path), err) in enumerate(zip(used_pairs, per_view_errors)):
        records.append({
            "idx": i,
            "rgb": str(rgb_path),
            "ir": str(ir_path),
            "error": float(err),
        })

    records_sorted = sorted(records, key=lambda x: x["error"], reverse=True)

    print("\nWorst pairs:")
    for r in records_sorted[:15]:
        print(f"{r['error']:.4f} px  {Path(r['rgb']).name} + {Path(r['ir']).name}")

    print("\nBest pairs:")
    for r in records_sorted[-10:]:
        print(f"{r['error']:.4f} px  {Path(r['rgb']).name} + {Path(r['ir']).name}")

    # =========================
    # 3. 复制好图
    # =========================
    kept = 0
    dropped = 0

    for r in records:
        rgb_path = Path(r["rgb"])
        ir_path = Path(r["ir"])
        err = r["error"]

        if err <= MAX_PAIR_ERROR:
            shutil.copy2(rgb_path, OUT_DIR / rgb_path.name)
            shutil.copy2(ir_path, OUT_DIR / ir_path.name)
            kept += 1
            print(f"[KEEP] {err:.4f} px  {rgb_path.name}")
        else:
            dropped += 1
            print(f"[DROP] {err:.4f} px  {rgb_path.name}")

    print("\n========== Summary ==========")
    print("Kept:", kept)
    print("Dropped:", dropped)
    print("Output:", OUT_DIR)

    # 保存本次完整报告
    report = {
        "pair_dir": str(PAIR_DIR),
        "out_dir": str(OUT_DIR),
        "max_pair_error": MAX_PAIR_ERROR,
        "ir_rms": float(ret_ir),
        "stereo_rms": float(ret_stereo),
        "K_ir": K_ir.tolist(),
        "D_ir": D_ir.reshape(-1).tolist(),
        "K_rgb": K_rgb.tolist(),
        "D_rgb": D_rgb.reshape(-1).tolist(),
        "R_rgb_from_ir": R.tolist(),
        "T_rgb_from_ir": T.reshape(-1).tolist(),
        "per_pair_errors": records,
    }

    Path("rgb_ir_stereo_filter_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("[SAVE] rgb_ir_stereo_filter_report.json")


if __name__ == "__main__":
    main()