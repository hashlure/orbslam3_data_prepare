from openni import openni2
import cv2
import numpy as np
import yaml
from pathlib import Path
import time
import argparse
import shutil
import sys


# ============================================================
# ORB-SLAM3 RGB-D dataset recorder for Astra Pro / OpenNI
#
# 改动重点：
# 1. association.txt 默认无表头，ORB-SLAM3 可直接读取。
# 2. 同时生成 association_orb.txt，内容与 association.txt 一致，防止误用。
# 3. 默认覆盖旧数据集，避免上午/晚上数据混在同一个 association 里。
# 4. ORB-SLAM3 YAML 自动补齐 Camera.bf 和 ThDepth。
# 5. Camera.RGB 默认设为 0，因为 ORB-SLAM3 通过 OpenCV 读取 PNG 后是 BGR 顺序。
# 6. 保存前检查有效深度数量，避免空深度帧污染数据集。
# ============================================================


# ============================================================
# 默认参数：可以在命令行覆盖
# ============================================================

DEFAULT_DIST_PATH = r"E:\arbbec\OpenNI_2.3.0.66\Windows\SDK\x64\Redist"
DEFAULT_CALIB_YAML = r"D:\CS231N\orbberc\3d\rgb_ir_stereo_calib.yaml"
DEFAULT_OUTPUT_DIR = r"D:\CS231N\orbberc\rgbd_dataset_001"

WIDTH = 640
HEIGHT = 480

MIN_DEPTH_M = 0.25
MAX_DEPTH_M = 4.0

# 如果你确认 depth/RGB 方向反了，再改 True
FLIP_DEPTH_LR = False
FLIP_RGB_LR = False

# 是否使用畸变参数做更精确投影
USE_DISTORTION_CORRECTION = True


# ============================================================
# 基础工具
# ============================================================

def fail(msg: str):
    print("[ERROR]", msg)
    sys.exit(1)


def ensure_clean_output_dir(output_dir: Path, overwrite: bool, append: bool):
    """
    默认逻辑：
    - overwrite=True：删除旧目录，重新采一包干净数据；
    - append=True：接着已有数据编号继续采；
    - 两者不能同时为 True。
    """
    if overwrite and append:
        fail("--overwrite 和 --append 不能同时使用")

    if output_dir.exists():
        has_old_data = (
            (output_dir / "rgb").exists()
            or (output_dir / "depth").exists()
            or (output_dir / "association.txt").exists()
            or (output_dir / "association_orb.txt").exists()
        )

        if overwrite:
            print("[WARN] overwrite enabled, removing old dataset:", output_dir)
            shutil.rmtree(output_dir)
            return

        if has_old_data and not append:
            fail(
                f"输出目录已存在且包含旧数据：{output_dir}\n"
                f"为避免混包，请加 --overwrite 重新采，或者加 --append 继续追加。"
            )


# ============================================================
# 读取标定 YAML
# ============================================================

def load_rgb_ir_calib(yaml_path):
    yaml_path = Path(yaml_path)
    if not yaml_path.exists():
        fail(f"标定文件不存在: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    required_keys = ["ir_depth_camera", "rgb_camera", "extrinsic"]
    for k in required_keys:
        if k not in data:
            fail(f"标定 YAML 缺少字段: {k}")

    K_ir = np.array(data["ir_depth_camera"]["camera_matrix"], dtype=np.float64)
    D_ir = np.array(data["ir_depth_camera"]["distortion_coefficients"], dtype=np.float64).reshape(1, -1)

    K_rgb = np.array(data["rgb_camera"]["camera_matrix"], dtype=np.float64)
    D_rgb = np.array(data["rgb_camera"]["distortion_coefficients"], dtype=np.float64).reshape(1, -1)

    R = np.array(data["extrinsic"]["R_rgb_from_ir"], dtype=np.float64)
    T = np.array(data["extrinsic"]["T_rgb_from_ir"], dtype=np.float64).reshape(3, 1)

    if K_ir.shape != (3, 3):
        fail("K_ir 不是 3x3")
    if K_rgb.shape != (3, 3):
        fail("K_rgb 不是 3x3")
    if R.shape != (3, 3):
        fail("R_rgb_from_ir 不是 3x3")
    if T.shape != (3, 1):
        fail("T_rgb_from_ir 不是 3x1")

    return data, K_ir, D_ir, K_rgb, D_rgb, R, T


# ============================================================
# raw depth 对齐到 RGB
# ============================================================

def align_depth_to_rgb(depth_mm, K_ir, D_ir, K_rgb, D_rgb, R, T, out_size=(640, 480)):
    """
    raw depth: IR/depth 像素坐标系下的深度图，单位 mm
    aligned_depth: RGB 像素坐标系下的深度图，单位 mm

    输出 aligned_depth 可直接作为 ORB-SLAM3 RGB-D 的 depth/*.png。
    """
    h, w = depth_mm.shape
    out_w, out_h = out_size

    aligned = np.zeros((out_h, out_w), dtype=np.uint16)

    vv, uu = np.indices((h, w))

    z = depth_mm.astype(np.float64) / 1000.0
    valid = (z > MIN_DEPTH_M) & (z < MAX_DEPTH_M)

    if not np.any(valid):
        return aligned

    u = uu[valid].astype(np.float64)
    v = vv[valid].astype(np.float64)
    z_valid = z[valid]

    if USE_DISTORTION_CORRECTION:
        pts = np.stack([u, v], axis=1).reshape(-1, 1, 2).astype(np.float64)
        undist = cv2.undistortPoints(pts, K_ir, D_ir)

        x_n = undist[:, 0, 0]
        y_n = undist[:, 0, 1]

        X_ir = x_n * z_valid
        Y_ir = y_n * z_valid
        Z_ir = z_valid
    else:
        fx_d, fy_d = K_ir[0, 0], K_ir[1, 1]
        cx_d, cy_d = K_ir[0, 2], K_ir[1, 2]

        X_ir = (u - cx_d) * z_valid / fx_d
        Y_ir = (v - cy_d) * z_valid / fy_d
        Z_ir = z_valid

    pts_ir = np.vstack((X_ir, Y_ir, Z_ir))  # 3 x N

    # IR/depth 坐标系 -> RGB 相机坐标系
    pts_rgb = R @ pts_ir + T

    X = pts_rgb[0, :]
    Y = pts_rgb[1, :]
    Z = pts_rgb[2, :]

    valid_z = Z > 0
    X = X[valid_z]
    Y = Y[valid_z]
    Z = Z[valid_z]

    if len(Z) == 0:
        return aligned

    if USE_DISTORTION_CORRECTION:
        pts3d = np.stack([X, Y, Z], axis=1).reshape(-1, 1, 3).astype(np.float64)

        projected, _ = cv2.projectPoints(
            pts3d,
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            K_rgb,
            D_rgb,
        )

        uc = np.round(projected[:, 0, 0]).astype(np.int32)
        vc = np.round(projected[:, 0, 1]).astype(np.int32)
    else:
        fx_c, fy_c = K_rgb[0, 0], K_rgb[1, 1]
        cx_c, cy_c = K_rgb[0, 2], K_rgb[1, 2]

        uc = np.round(fx_c * X / Z + cx_c).astype(np.int32)
        vc = np.round(fy_c * Y / Z + cy_c).astype(np.int32)

    z_mm_rgb = np.clip(Z * 1000.0, 0, 65535).astype(np.uint16)

    inside = (uc >= 0) & (uc < out_w) & (vc >= 0) & (vc < out_h)

    uc = uc[inside]
    vc = vc[inside]
    z_mm_rgb = z_mm_rgb[inside]

    if len(z_mm_rgb) == 0:
        return aligned

    # z-buffer：同一个 RGB 像素有多个 depth 点时，保留更近的点
    # 远点先写，近点后写
    order = np.argsort(z_mm_rgb)[::-1]

    uc = uc[order]
    vc = vc[order]
    z_mm_rgb = z_mm_rgb[order]

    aligned[vc, uc] = z_mm_rgb

    return aligned


# ============================================================
# 可视化 depth
# ============================================================

def depth_to_colormap(depth_mm, max_mm=4000):
    depth = np.clip(depth_mm, 0, max_mm).astype(np.float32)
    vis = (depth / max_mm * 255).astype(np.uint8)
    color = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    color[depth_mm == 0] = (0, 0, 0)
    return color


# ============================================================
# 数据集文件写入
# ============================================================

def prepare_dataset_dirs(output_dir):
    output_dir = Path(output_dir)
    rgb_dir = output_dir / "rgb"
    depth_dir = output_dir / "depth"

    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    return output_dir, rgb_dir, depth_dir


def find_next_index(rgb_dir):
    existing = sorted(rgb_dir.glob("*.png"))
    if not existing:
        return 0

    nums = []
    for p in existing:
        try:
            nums.append(int(p.stem))
        except ValueError:
            pass

    return max(nums) + 1 if nums else 0


def write_camera_yaml(output_dir, calib_data, K_rgb, D_rgb, width, height, save_fps):
    output_dir = Path(output_dir)

    camera_yaml = {
        "dataset_type": "rgbd_aligned_to_rgb",
        "image_width": int(width),
        "image_height": int(height),
        "depth_unit": "millimeter",
        "depth_scale_to_meter": 0.001,
        "DepthMapFactor": 1000.0,
        "rgb_camera": {
            "camera_matrix": K_rgb.tolist(),
            "distortion_model": "plumb_bob",
            "distortion_coefficients": D_rgb.reshape(-1).tolist(),
        },
        "recording": {
            "save_fps": float(save_fps),
            "rgb_format": "png_saved_by_opencv",
            "depth_format": "uint16_png_millimeter_aligned_to_rgb",
        },
        "source_calibration": calib_data,
    }

    with open(output_dir / "camera.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(
            camera_yaml,
            f,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
        )

    print("[SAVE] camera.yaml")


def write_orbslam3_yaml(output_dir, K_rgb, D_rgb, width, height, save_fps, bf, th_depth, camera_rgb):
    """
    保存 ORB-SLAM3 RGB-D 配置。
    注意：
    - depth 是 uint16 PNG，单位 mm，因此 DepthMapFactor=1000.0。
    - Camera.bf 和 ThDepth 对 RGB-D 模式是必填项。
    - Camera.RGB 建议为 0，因为 ORB-SLAM3 用 OpenCV imread 后图像内存顺序是 BGR。
    """
    output_dir = Path(output_dir)

    fx = float(K_rgb[0, 0])
    fy = float(K_rgb[1, 1])
    cx = float(K_rgb[0, 2])
    cy = float(K_rgb[1, 2])

    d = D_rgb.reshape(-1)
    k1 = float(d[0]) if len(d) > 0 else 0.0
    k2 = float(d[1]) if len(d) > 1 else 0.0
    p1 = float(d[2]) if len(d) > 2 else 0.0
    p2 = float(d[3]) if len(d) > 3 else 0.0
    k3 = float(d[4]) if len(d) > 4 else 0.0

    text = f"""%YAML:1.0

# Astra Pro RGB-D dataset config for ORB-SLAM3
# depth images: uint16 PNG, aligned to RGB, unit = millimeter

Camera.type: "PinHole"

Camera.fx: {fx:.12f}
Camera.fy: {fy:.12f}
Camera.cx: {cx:.12f}
Camera.cy: {cy:.12f}

Camera.k1: {k1:.12f}
Camera.k2: {k2:.12f}
Camera.p1: {p1:.12f}
Camera.p2: {p2:.12f}
Camera.k3: {k3:.12f}

Camera.width: {int(width)}
Camera.height: {int(height)}
Camera.fps: {float(save_fps):.6f}

# 0 = BGR, 1 = RGB. OpenCV imread gives BGR.
Camera.RGB: {int(camera_rgb)}

# Required by ORB-SLAM3 RGB-D mode.
Camera.bf: {float(bf):.6f}
ThDepth: {float(th_depth):.6f}

DepthMapFactor: 1000.0

ORBextractor.nFeatures: 1200
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7

Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
"""

    # 两个文件都写，服务器上你随便用哪个都行
    for name in ["orbslam3_rgbd.yaml", "orbslam3_rgbd_fixed.yaml", "aaa.yaml"]:
        (output_dir / name).write_text(text, encoding="utf-8")

    print("[SAVE] orbslam3_rgbd.yaml")
    print("[SAVE] orbslam3_rgbd_fixed.yaml")
    print("[SAVE] aaa.yaml")


def write_readme(output_dir):
    output_dir = Path(output_dir)
    text = """# RGB-D dataset for ORB-SLAM3

目录结构：
- rgb/*.png
- depth/*.png
- association.txt
- association_orb.txt
- timestamps.txt
- camera.yaml
- orbslam3_rgbd_fixed.yaml
- aaa.yaml

注意：
1. association.txt 和 association_orb.txt 都没有表头，ORB-SLAM3 可以直接读取。
2. depth/*.png 是 16-bit uint16，单位 mm。
3. ORB-SLAM3 RGB-D 使用 DepthMapFactor: 1000.0。
4. 每次新采数据建议使用 --overwrite，避免不同时间段的数据混到一个包里。

服务器运行示例：
cd ~/ORB_SLAM3
./Examples/RGB-D/rgbd_tum ./Vocabulary/ORBvoc.txt /root/rgbd_dataset_001/aaa.yaml /root/rgbd_dataset_001 /root/rgbd_dataset_001/association_orb.txt

生成点云示例：
python3 make_dense_color_cloud.py --dataset /root/rgbd_dataset_001 --trajectory /root/ORB_SLAM3/CameraTrajectory.txt --settings /root/rgbd_dataset_001/aaa.yaml --association /root/rgbd_dataset_001/association_orb.txt --output /root/ORB_SLAM3/test_cloud.ply --every 10 --stride 2 --voxel 0.02
"""
    (output_dir / "README_ORBSLAM3.txt").write_text(text, encoding="utf-8")
    print("[SAVE] README_ORBSLAM3.txt")


def open_dataset_files(output_dir, append):
    """
    association.txt 和 association_orb.txt 都写无表头版本。
    timestamps.txt 也不写表头，避免后处理脚本读到注释。
    """
    mode = "a" if append else "w"

    association_path = output_dir / "association.txt"
    association_orb_path = output_dir / "association_orb.txt"
    timestamps_path = output_dir / "timestamps.txt"

    association_file = open(association_path, mode, encoding="utf-8")
    association_orb_file = open(association_orb_path, mode, encoding="utf-8")
    timestamps_file = open(timestamps_path, mode, encoding="utf-8")

    return association_file, association_orb_file, timestamps_file


def append_dataset_line(association_file, association_orb_file, timestamps_file, timestamp, idx):
    name = f"{idx:06d}.png"

    rgb_path = f"rgb/{name}"
    depth_path = f"depth/{name}"

    # ORB-SLAM3 RGB-D / TUM 常用 association 格式：
    # rgb_timestamp rgb_path depth_timestamp depth_path
    line = f"{timestamp:.6f} {rgb_path} {timestamp:.6f} {depth_path}\n"

    association_file.write(line)
    association_file.flush()

    association_orb_file.write(line)
    association_orb_file.flush()

    timestamps_file.write(f"{timestamp:.6f}\n")
    timestamps_file.flush()


def save_frame(rgb, aligned_depth, rgb_dir, depth_dir, idx):
    name = f"{idx:06d}.png"

    rgb_path = rgb_dir / name
    depth_path = depth_dir / name

    ok_rgb = cv2.imwrite(str(rgb_path), rgb)
    ok_depth = cv2.imwrite(str(depth_path), aligned_depth)

    return ok_rgb, ok_depth, rgb_path, depth_path


# ============================================================
# 主程序
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dist-path", type=str, default=DEFAULT_DIST_PATH)
    parser.add_argument("--calib", type=str, default=DEFAULT_CALIB_YAML)
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--rgb-index", type=int, default=1)

    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    parser.add_argument("--save-fps", type=float, default=10.0)

    parser.add_argument("--min-depth", type=float, default=0.25)
    parser.add_argument("--max-depth", type=float, default=4.0)
    parser.add_argument("--min-valid-depth", type=int, default=3000)

    parser.add_argument("--bf", type=float, default=40.0)
    parser.add_argument("--th-depth", type=float, default=40.0)
    parser.add_argument("--camera-rgb", type=int, default=0, choices=[0, 1])

    parser.add_argument("--flip-rgb-lr", action="store_true")
    parser.add_argument("--flip-depth-lr", action="store_true")
    parser.add_argument("--no-distortion-correction", action="store_true")

    parser.add_argument("--overwrite", action="store_true", help="删除旧输出目录，重新采集")
    parser.add_argument("--append", action="store_true", help="在已有数据集后继续追加")

    args = parser.parse_args()

    global MIN_DEPTH_M, MAX_DEPTH_M, FLIP_RGB_LR, FLIP_DEPTH_LR, USE_DISTORTION_CORRECTION
    MIN_DEPTH_M = args.min_depth
    MAX_DEPTH_M = args.max_depth
    FLIP_RGB_LR = args.flip_rgb_lr
    FLIP_DEPTH_LR = args.flip_depth_lr
    USE_DISTORTION_CORRECTION = not args.no_distortion_correction

    width = int(args.width)
    height = int(args.height)

    output_dir = Path(args.output)

    # 为了防止混包，默认如果发现旧数据就拒绝运行。
    # 你要新采一包就加 --overwrite，要续采就加 --append。
    ensure_clean_output_dir(output_dir, overwrite=args.overwrite, append=args.append)

    output_dir, rgb_dir, depth_dir = prepare_dataset_dirs(output_dir)

    calib_data, K_ir, D_ir, K_rgb, D_rgb, R, T = load_rgb_ir_calib(args.calib)

    print("[INFO] Loaded calibration:", args.calib)
    print("K_rgb =\n", K_rgb)
    print("D_rgb =", D_rgb.reshape(-1))
    print("K_ir =\n", K_ir)
    print("D_ir =", D_ir.reshape(-1))
    print("R_rgb_from_ir =\n", R)
    print("T_rgb_from_ir =", T.reshape(-1))
    print("[INFO] output:", output_dir)
    print("[INFO] overwrite:", args.overwrite, "append:", args.append)
    print("[INFO] distortion correction:", USE_DISTORTION_CORRECTION)
    print("[INFO] Camera.RGB for ORB-SLAM3:", args.camera_rgb)

    write_camera_yaml(output_dir, calib_data, K_rgb, D_rgb, width, height, args.save_fps)
    write_orbslam3_yaml(
        output_dir=output_dir,
        K_rgb=K_rgb,
        D_rgb=D_rgb,
        width=width,
        height=height,
        save_fps=args.save_fps,
        bf=args.bf,
        th_depth=args.th_depth,
        camera_rgb=args.camera_rgb,
    )
    write_readme(output_dir)

    association_file, association_orb_file, timestamps_file = open_dataset_files(output_dir, append=args.append)

    next_idx = find_next_index(rgb_dir) if args.append else 0

    # OpenNI depth
    openni2.initialize(args.dist_path)
    dev = openni2.Device.open_any()
    depth_stream = dev.create_stream(openni2.SENSOR_DEPTH)

    try:
        depth_stream.set_mirroring_enabled(False)
        print("[INFO] depth mirror disabled")
    except Exception as e:
        print("[WARN] cannot set depth mirror:", e)

    depth_stream.start()

    # RGB
    rgb_cap = cv2.VideoCapture(args.rgb_index, cv2.CAP_DSHOW)
    if not rgb_cap.isOpened():
        fail(f"Cannot open RGB camera index {args.rgb_index}")

    rgb_cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    rgb_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    actual_w = int(rgb_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(rgb_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] RGB actual size: {actual_w} x {actual_h}")

    recording = False
    last_save_time = 0.0
    save_interval = 1.0 / args.save_fps if args.save_fps > 0 else 0.0

    cv2.namedWindow("RGB", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Aligned Depth", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Overlay", cv2.WINDOW_NORMAL)

    print("\n[USAGE]")
    print("  r: 开始/继续录制")
    print("  p: 暂停录制")
    print("  s: 手动保存单帧")
    print("  q: 退出")
    print("\n[OUTPUT]")
    print("  dataset:", output_dir)
    print("  rgb:", rgb_dir)
    print("  depth:", depth_dir)
    print("  association:", output_dir / "association.txt")
    print("  association_orb:", output_dir / "association_orb.txt")
    print("\n[IMPORTANT]")
    print("  association.txt 无表头，可直接给 ORB-SLAM3。")
    print("  depth/*.png 是 16-bit aligned depth，单位 mm。")
    print("  ORB-SLAM3 RGB-D 使用 DepthMapFactor: 1000.0。")
    print("  新采数据建议用 --overwrite，避免混包。\n")

    saved_count = 0

    try:
        while True:
            # ---------- RGB ----------
            ret, rgb = rgb_cap.read()
            if not ret or rgb is None:
                print("[WARN] failed to read RGB")
                continue

            rgb = cv2.resize(rgb, (width, height))

            if FLIP_RGB_LR:
                rgb = cv2.flip(rgb, 1)

            # ---------- Depth ----------
            depth_frame = depth_stream.read_frame()
            depth_data = depth_frame.get_buffer_as_uint16()
            depth = np.frombuffer(depth_data, dtype=np.uint16).copy()

            if depth.size != width * height:
                print("[WARN] unexpected depth size:", depth.size, "expected:", width * height)
                continue

            depth = depth.reshape((height, width))

            if FLIP_DEPTH_LR:
                depth = cv2.flip(depth, 1)

            # ---------- Align ----------
            aligned_depth = align_depth_to_rgb(
                depth_mm=depth,
                K_ir=K_ir,
                D_ir=D_ir,
                K_rgb=K_rgb,
                D_rgb=D_rgb,
                R=R,
                T=T,
                out_size=(width, height),
            )

            valid_count = int(np.count_nonzero(aligned_depth))

            # ---------- Preview ----------
            depth_color = depth_to_colormap(aligned_depth, max_mm=int(args.max_depth * 1000))
            overlay = cv2.addWeighted(rgb, 0.65, depth_color, 0.35, 0)

            status = "REC" if recording else "PAUSE"

            color = (0, 0, 255) if recording else (0, 255, 255)
            cv2.putText(
                overlay,
                f"{status} | next: {next_idx:06d} | saved: {saved_count} | valid depth: {valid_count}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                color,
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                overlay,
                "r: record | p: pause | s: save one | q: quit",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if valid_count < args.min_valid_depth:
                cv2.putText(
                    overlay,
                    f"LOW DEPTH VALID PIXELS < {args.min_valid_depth}, frame will not be saved",
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("RGB", rgb)
            cv2.imshow("Aligned Depth", depth_color)
            cv2.imshow("Overlay", overlay)

            now = time.time()

            should_save = False
            manual_save = False

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("r"):
                recording = True
                print("[STATE] recording")

            if key == ord("p"):
                recording = False
                print("[STATE] paused")

            if key == ord("s"):
                should_save = True
                manual_save = True

            if recording and (now - last_save_time >= save_interval):
                should_save = True

            if should_save:
                if valid_count < args.min_valid_depth:
                    print(
                        f"[SKIP] low valid depth: {valid_count} < {args.min_valid_depth}, "
                        f"manual={manual_save}"
                    )
                    last_save_time = now
                    continue

                timestamp = time.time()

                ok_rgb, ok_depth, rgb_path, depth_path = save_frame(
                    rgb=rgb,
                    aligned_depth=aligned_depth,
                    rgb_dir=rgb_dir,
                    depth_dir=depth_dir,
                    idx=next_idx,
                )

                if ok_rgb and ok_depth:
                    append_dataset_line(
                        association_file=association_file,
                        association_orb_file=association_orb_file,
                        timestamps_file=timestamps_file,
                        timestamp=timestamp,
                        idx=next_idx,
                    )

                    print(
                        f"[SAVE] {next_idx:06d} "
                        f"t={timestamp:.6f} "
                        f"rgb={rgb_path.name} depth={depth_path.name} "
                        f"manual={manual_save} valid_depth={valid_count}"
                    )

                    next_idx += 1
                    saved_count += 1
                    last_save_time = now
                else:
                    print(f"[ERROR] save failed: rgb={ok_rgb}, depth={ok_depth}")

    finally:
        association_file.close()
        association_orb_file.close()
        timestamps_file.close()

        try:
            depth_stream.stop()
        except Exception:
            pass

        try:
            openni2.unload()
        except Exception:
            pass

        rgb_cap.release()
        cv2.destroyAllWindows()

        print("[DONE] dataset saved to:", output_dir)
        print("[DONE] saved frames:", saved_count)
        print("[DONE] ORB association:", output_dir / "association_orb.txt")
        print("[DONE] ORB config:", output_dir / "aaa.yaml")


if __name__ == "__main__":
    main()
