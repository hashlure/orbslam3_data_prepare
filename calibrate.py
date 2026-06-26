import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def make_object_points(pattern_size, square_size):
    """
    pattern_size: (cols, rows), 内角点数量，不是方格数量
    square_size: 方格边长，单位建议用 m
    """
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= square_size
    return objp


def open_camera(camera_index, width, height, fps):
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera index {camera_index}. "
            f"Try --camera 1, --camera 2, etc."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"[INFO] Camera opened.")
    print(f"[INFO] Requested: {width}x{height}@{fps}")
    print(f"[INFO] Actual:    {actual_w}x{actual_h}@{actual_fps}")

    return cap


def command_capture(args):
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    pattern_size = (args.cols, args.rows)

    cap = open_camera(args.camera, args.width, args.height, args.fps)

    print("\n[USAGE]")
    print("  SPACE / s : save current frame if chessboard is detected")
    print("  a         : save current frame even if chessboard is not detected")
    print("  q / ESC   : quit\n")

    saved = 0

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] Failed to read frame.")
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        found, corners = cv2.findChessboardCorners(
            gray,
            pattern_size,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH
            + cv2.CALIB_CB_NORMALIZE_IMAGE
            + cv2.CALIB_CB_FAST_CHECK,
        )

        vis = frame.copy()

        if found:
            corners_refined = cv2.cornerSubPix(
                gray,
                corners,
                winSize=(11, 11),
                zeroZone=(-1, -1),
                criteria=criteria,
            )
            cv2.drawChessboardCorners(vis, pattern_size, corners_refined, found)

            status = f"FOUND | saved={saved}"
            color = (0, 255, 0)
        else:
            status = f"NOT FOUND | saved={saved}"
            color = (0, 0, 255)

        cv2.putText(
            vis,
            status,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            vis,
            "SPACE/s: save detected | a: save anyway | q/ESC: quit",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Astra RGB calibration capture", vis)

        key = cv2.waitKey(1) & 0xFF

        if key in [27, ord("q")]:
            break

        if key in [ord(" "), ord("s")]:
            if found:
                filename = output_dir / f"calib_{saved:03d}.png"
                cv2.imwrite(str(filename), frame)
                print(f"[SAVE] {filename}")
                saved += 1
            else:
                print("[SKIP] Chessboard not detected. Press 'a' to force save.")

        if key == ord("a"):
            filename = output_dir / f"calib_{saved:03d}_unchecked.png"
            cv2.imwrite(str(filename), frame)
            print(f"[SAVE unchecked] {filename}")
            saved += 1

    cap.release()
    cv2.destroyAllWindows()

    print(f"[DONE] Saved {saved} images to {output_dir}")


def compute_reprojection_error(objpoints, imgpoints, rvecs, tvecs, K, D):
    total_error_sq = 0.0
    total_points = 0

    per_view_errors = []

    for i in range(len(objpoints)):
        projected, _ = cv2.projectPoints(
            objpoints[i],
            rvecs[i],
            tvecs[i],
            K,
            D,
        )

        error = cv2.norm(imgpoints[i], projected, cv2.NORM_L2)
        n = len(projected)

        rmse = np.sqrt((error * error) / n)
        per_view_errors.append(float(rmse))

        total_error_sq += error * error
        total_points += n

    mean_error = np.sqrt(total_error_sq / total_points)
    return float(mean_error), per_view_errors


def write_ros_style_yaml(
    path,
    image_width,
    image_height,
    K,
    D,
    reprojection_error,
    camera_name="astra_pro_rgb",
):
    """
    写一个接近 ROS camera_info 风格的 YAML。
    distortion_model 使用 OpenCV 常见 plumb_bob:
    D = [k1, k2, p1, p2, k3]
    """

    D_flat = D.reshape(-1).tolist()

    # ROS camera_info 常见字段
    # R 对单目相机是单位阵
    R = np.eye(3, dtype=np.float64)

    # P 是 projection matrix，单目情况下通常可写成 [K | 0]
    P = np.zeros((3, 4), dtype=np.float64)
    P[:3, :3] = K

    def fmt_list(values):
        return "[" + ", ".join(f"{float(v):.12g}" for v in values) + "]"

    text = f"""%YAML:1.0
# Astra Pro RGB camera calibration
# image_width and image_height must match the resolution used during calibration.
camera_name: {camera_name}
image_width: {int(image_width)}
image_height: {int(image_height)}

camera_matrix:
  rows: 3
  cols: 3
  data: {fmt_list(K.reshape(-1))}

distortion_model: plumb_bob

distortion_coefficients:
  rows: 1
  cols: {len(D_flat)}
  data: {fmt_list(D_flat)}

rectification_matrix:
  rows: 3
  cols: 3
  data: {fmt_list(R.reshape(-1))}

projection_matrix:
  rows: 3
  cols: 4
  data: {fmt_list(P.reshape(-1))}

reprojection_error_px: {float(reprojection_error):.12g}
"""
    Path(path).write_text(text, encoding="utf-8")


def write_opencv_yaml(path, K, D, image_width, image_height, reprojection_error):
    """
    OpenCV FileStorage 风格 YAML，方便 cv2.FileStorage 读取。
    """
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)

    if not fs.isOpened():
        raise RuntimeError(f"Cannot open yaml for writing: {path}")

    fs.write("image_width", int(image_width))
    fs.write("image_height", int(image_height))
    fs.write("camera_matrix", K)
    fs.write("distortion_coefficients", D)
    fs.write("reprojection_error_px", float(reprojection_error))
    fs.release()


def command_calibrate(args):
    image_dir = Path(args.images)
    image_paths = sorted(
        list(image_dir.glob("*.png"))
        + list(image_dir.glob("*.jpg"))
        + list(image_dir.glob("*.jpeg"))
    )

    if len(image_paths) == 0:
        raise RuntimeError(f"No images found in {image_dir}")

    pattern_size = (args.cols, args.rows)
    objp = make_object_points(pattern_size, args.square_size)

    objpoints = []
    imgpoints = []

    image_size = None
    used_images = []
    rejected_images = []

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )

    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            rejected_images.append(str(path))
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        image_size = gray.shape[::-1]  # (width, height)

        found, corners = cv2.findChessboardCorners(
            gray,
            pattern_size,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH
            + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )

        if not found:
            print(f"[REJECT] chessboard not found: {path.name}")
            rejected_images.append(str(path))
            continue

        corners_refined = cv2.cornerSubPix(
            gray,
            corners,
            winSize=(11, 11),
            zeroZone=(-1, -1),
            criteria=criteria,
        )

        objpoints.append(objp.copy())
        imgpoints.append(corners_refined)
        used_images.append(str(path))

        if args.show_corners:
            vis = img.copy()
            cv2.drawChessboardCorners(vis, pattern_size, corners_refined, found)
            cv2.imshow("detected corners", vis)
            cv2.waitKey(100)

    if args.show_corners:
        cv2.destroyAllWindows()

    print(f"[INFO] Total images: {len(image_paths)}")
    print(f"[INFO] Used images:  {len(used_images)}")
    print(f"[INFO] Rejected:     {len(rejected_images)}")

    if len(used_images) < args.min_images:
        raise RuntimeError(
            f"Only {len(used_images)} valid images. "
            f"Need at least {args.min_images}. Capture more images."
        )

    # 标定
    flags = 0

    # 如果你确定普通相机 skew 为 0，一般不需要特殊设置。
    # 这里使用 OpenCV 默认畸变模型。
    ret, K, D, rvecs, tvecs = cv2.calibrateCamera(
        objpoints,
        imgpoints,
        image_size,
        None,
        None,
        flags=flags,
    )

    mean_error, per_view_errors = compute_reprojection_error(
        objpoints,
        imgpoints,
        rvecs,
        tvecs,
        K,
        D,
    )

    print("\n========== Calibration Result ==========")
    print(f"Image size: {image_size[0]} x {image_size[1]}")
    print(f"RMS error returned by calibrateCamera: {ret:.6f} px")
    print(f"Mean reprojection RMSE:               {mean_error:.6f} px")
    print("\nCamera matrix K:")
    print(K)
    print("\nDistortion coefficients D:")
    print(D.reshape(-1))
    print("========================================\n")

    output_yaml = Path(args.output)
    output_yaml.parent.mkdir(parents=True, exist_ok=True)

    write_ros_style_yaml(
        output_yaml,
        image_width=image_size[0],
        image_height=image_size[1],
        K=K,
        D=D,
        reprojection_error=mean_error,
        camera_name=args.camera_name,
    )

    opencv_yaml = output_yaml.with_suffix(".opencv.yaml")
    write_opencv_yaml(
        opencv_yaml,
        K=K,
        D=D,
        image_width=image_size[0],
        image_height=image_size[1],
        reprojection_error=mean_error,
    )

    report = {
        "image_size": [image_size[0], image_size[1]],
        "pattern_size_inner_corners": [args.cols, args.rows],
        "square_size": args.square_size,
        "used_images": used_images,
        "rejected_images": rejected_images,
        "rms_error_returned_by_calibrateCamera": float(ret),
        "mean_reprojection_error_px": mean_error,
        "per_view_errors_px": per_view_errors,
        "camera_matrix": K.tolist(),
        "distortion_coefficients": D.reshape(-1).tolist(),
    }

    report_path = output_yaml.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[SAVE] ROS-style YAML:    {output_yaml}")
    print(f"[SAVE] OpenCV YAML:       {opencv_yaml}")
    print(f"[SAVE] Calibration report:{report_path}")

    if mean_error > 1.0:
        print(
            "\n[WARN] Reprojection error is relatively large. "
            "Check board flatness, image blur, pattern size, square size, and pose diversity."
        )
    elif mean_error > 0.5:
        print(
            "\n[NOTE] Reprojection error is usable for many tasks, "
            "but for accurate robot localization you may want better images."
        )
    else:
        print("\n[OK] Reprojection error looks good.")


def load_ros_style_yaml_simple(path):
    """
    只解析本脚本写出的 YAML，不依赖 PyYAML。
    """
    text = Path(path).read_text(encoding="utf-8")

    def extract_data_block(name):
        key = f"{name}:"
        idx = text.find(key)
        if idx < 0:
            raise RuntimeError(f"Cannot find {name} in {path}")

        sub = text[idx:]
        data_idx = sub.find("data:")
        if data_idx < 0:
            raise RuntimeError(f"Cannot find data for {name}")

        line = sub[data_idx:].splitlines()[0]
        arr = line.split("data:", 1)[1].strip()
        arr = arr.strip("[]")
        vals = [float(x.strip()) for x in arr.split(",") if x.strip()]
        return vals

    K_vals = extract_data_block("camera_matrix")
    D_vals = extract_data_block("distortion_coefficients")

    K = np.array(K_vals, dtype=np.float64).reshape(3, 3)
    D = np.array(D_vals, dtype=np.float64).reshape(1, -1)

    return K, D


def command_undistort(args):
    K, D = load_ros_style_yaml_simple(args.yaml)

    img = cv2.imread(args.image)
    if img is None:
        raise RuntimeError(f"Cannot read image: {args.image}")

    h, w = img.shape[:2]

    newK, roi = cv2.getOptimalNewCameraMatrix(
        K,
        D,
        (w, h),
        alpha=args.alpha,
        newImgSize=(w, h),
    )

    undistorted = cv2.undistort(img, K, D, None, newK)

    if args.output:
        cv2.imwrite(args.output, undistorted)
        print(f"[SAVE] {args.output}")

    show = np.hstack([img, undistorted])
    cv2.imshow("left: original | right: undistorted", show)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Astra Pro RGB camera calibration helper"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # capture
    p_cap = subparsers.add_parser("capture", help="Capture RGB chessboard images")
    p_cap.add_argument("--camera", type=int, default=0, help="RGB camera index")
    p_cap.add_argument("--width", type=int, default=640)
    p_cap.add_argument("--height", type=int, default=480)
    p_cap.add_argument("--fps", type=int, default=30)
    p_cap.add_argument("--output", type=str, default="calib_imgs")
    p_cap.add_argument("--cols", type=int, default=9, help="inner corners columns")
    p_cap.add_argument("--rows", type=int, default=6, help="inner corners rows")
    p_cap.set_defaults(func=command_capture)

    # calibrate
    p_cal = subparsers.add_parser("calibrate", help="Calibrate camera from images")
    p_cal.add_argument("--images", type=str, default="calib_imgs")
    p_cal.add_argument("--cols", type=int, default=9, help="inner corners columns")
    p_cal.add_argument("--rows", type=int, default=6, help="inner corners rows")
    p_cal.add_argument(
        "--square-size",
        type=float,
        default=0.025,
        help="square size, meters recommended. Example: 0.025 for 25 mm",
    )
    p_cal.add_argument("--min-images", type=int, default=20)
    p_cal.add_argument("--output", type=str, default="astra_rgb_calib.yaml")
    p_cal.add_argument("--camera-name", type=str, default="astra_pro_rgb")
    p_cal.add_argument("--show-corners", action="store_true")
    p_cal.set_defaults(func=command_calibrate)

    # undistort
    p_und = subparsers.add_parser("undistort", help="Undistort one image using YAML")
    p_und.add_argument("--yaml", type=str, default="astra_rgb_calib.yaml")
    p_und.add_argument("--image", type=str, required=True)
    p_und.add_argument("--output", type=str, default="undistorted.png")
    p_und.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="0 crops invalid pixels, 1 keeps all pixels",
    )
    p_und.set_defaults(func=command_undistort)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
    #采集图片命令：注意使用的是内角点数，cols-1,rows-1
    #python calibrate.py capture --camera 1 --width 640 --height 480 --cols 10 --rows 7 --output calib_imgs
    #标定命令，输出三个配置文件
    #python calibrate.py calibrate --images calib_imgs_filtered --cols 10 --rows 7 --square-size 0.015 --output astra_rgb_calib.yaml --show-corners
    #python calibrate.py undistort --yaml astra_rgb_calib.yaml --image calib_imgs\calib_000.png --output undistorted.png