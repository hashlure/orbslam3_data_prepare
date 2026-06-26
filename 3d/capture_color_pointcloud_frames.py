from openni import openni2
import cv2
import numpy as np
import open3d as o3d
import yaml
from pathlib import Path


# ============================================================
# 1. 路径与设备参数
# ============================================================

DIST_PATH = r"E:\arbbec\OpenNI_2.3.0.66\Windows\SDK\x64\Redist"

# 你的 RGB-IR/depth 标定 YAML
CALIB_YAML = r"D:\CS231N\orbberc\3d\rgb_ir_stereo_calib.yaml"

# RGB 摄像头编号
RGB_CAMERA_INDEX = 1

WIDTH = 640
HEIGHT = 480

# 根据你前面调试结果设置
# 如果 depth 左右还是反的，改成 True
FLIP_DEPTH_LR = False
FLIP_RGB_LR = False

# 点云深度范围，单位 m
MIN_DEPTH_M = 0.25
MAX_DEPTH_M = 4.0

# 保存点云时的体素下采样，单位 m
# 0.005 = 5mm，点云比较细；0.01 = 1cm，更轻量
# 如果想保存最密集点云，设为 0
VOXEL_SIZE = 0.005

# 是否用畸变参数做更精确的 depth->RGB 投影
# True 更准，但会稍慢；False 更快
USE_DISTORTION_CORRECTION = True

# 输出目录，给后面的离线 ICP 融合使用
OUT_DIR = Path(r"D:\CS231N\orbberc\3d\pointcloud_frames")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. 读取 YAML 标定文件
# ============================================================

def load_rgb_ir_calib(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    K_ir = np.array(
        data["ir_depth_camera"]["camera_matrix"],
        dtype=np.float64
    )

    D_ir = np.array(
        data["ir_depth_camera"]["distortion_coefficients"],
        dtype=np.float64
    ).reshape(1, -1)

    K_rgb = np.array(
        data["rgb_camera"]["camera_matrix"],
        dtype=np.float64
    )

    D_rgb = np.array(
        data["rgb_camera"]["distortion_coefficients"],
        dtype=np.float64
    ).reshape(1, -1)

    R = np.array(
        data["extrinsic"]["R_rgb_from_ir"],
        dtype=np.float64
    )

    T = np.array(
        data["extrinsic"]["T_rgb_from_ir"],
        dtype=np.float64
    ).reshape(3, 1)

    return K_ir, D_ir, K_rgb, D_rgb, R, T


# ============================================================
# 3. raw depth 对齐到 RGB 像素坐标
# ============================================================

def align_depth_to_rgb(depth_mm, K_ir, D_ir, K_rgb, D_rgb, R, T, out_size=(640, 480)):
    """
    输入：
        depth_mm: 原始 depth 图，单位 mm，坐标系是 IR/depth 像素坐标
        K_ir, D_ir: IR/depth 相机内参和畸变
        K_rgb, D_rgb: RGB 相机内参和畸变
        R,T: p_rgb = R * p_ir + T

    输出：
        aligned_depth: 已对齐到 RGB 图像坐标系的 depth，单位 mm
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
        # depth 像素去畸变，得到归一化坐标 x_n, y_n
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

    # 投影到 RGB 像素
    if USE_DISTORTION_CORRECTION:
        pts3d = np.stack([X, Y, Z], axis=1).reshape(-1, 1, 3).astype(np.float64)

        projected, _ = cv2.projectPoints(
            pts3d,
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            K_rgb,
            D_rgb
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

    # z-buffer：多个 depth 点投影到同一个 RGB 像素时，保留更近的
    # 为了效率，按深度从远到近排序，近点最后覆盖远点
    order = np.argsort(z_mm_rgb)[::-1]
    uc = uc[order]
    vc = vc[order]
    z_mm_rgb = z_mm_rgb[order]

    aligned[vc, uc] = z_mm_rgb

    return aligned


# ============================================================
# 4. aligned RGB-D 生成彩色点云
# ============================================================

def rgbd_to_color_pointcloud(rgb_bgr, aligned_depth_mm, K_rgb, D_rgb):
    """
    aligned_depth 已经在 RGB 像素坐标系下，所以用 RGB 内参反投影。

    输出点云坐标系：
        X: 图像右方
        Y: 图像下方
        Z: 相机前方
        单位：m
    """
    h, w = aligned_depth_mm.shape
    vv, uu = np.indices((h, w))

    z = aligned_depth_mm.astype(np.float64) / 1000.0
    valid = (z > MIN_DEPTH_M) & (z < MAX_DEPTH_M)

    if not np.any(valid):
        return None

    u = uu[valid].astype(np.float64)
    v = vv[valid].astype(np.float64)
    z_valid = z[valid]

    if USE_DISTORTION_CORRECTION:
        pts = np.stack([u, v], axis=1).reshape(-1, 1, 2).astype(np.float64)
        undist = cv2.undistortPoints(pts, K_rgb, D_rgb)

        x_n = undist[:, 0, 0]
        y_n = undist[:, 0, 1]

        X = x_n * z_valid
        Y = y_n * z_valid
        Z = z_valid

    else:
        fx = K_rgb[0, 0]
        fy = K_rgb[1, 1]
        cx = K_rgb[0, 2]
        cy = K_rgb[1, 2]

        X = (u - cx) * z_valid / fx
        Y = (v - cy) * z_valid / fy
        Z = z_valid

    points = np.stack([X, Y, Z], axis=1)

    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    colors = rgb[valid].astype(np.float64) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    pcd.remove_non_finite_points()

    if VOXEL_SIZE is not None and VOXEL_SIZE > 0:
        pcd = pcd.voxel_down_sample(VOXEL_SIZE)

    return pcd


# ============================================================
# 5. 可视化 depth
# ============================================================

def depth_to_colormap(depth_mm, max_mm=4000):
    depth = np.clip(depth_mm, 0, max_mm).astype(np.float32)
    vis = (depth / max_mm * 255).astype(np.uint8)
    color = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    color[depth_mm == 0] = (0, 0, 0)
    return color


# ============================================================
# 6. 主程序
# ============================================================

def main():
    K_ir, D_ir, K_rgb, D_rgb, R, T = load_rgb_ir_calib(CALIB_YAML)

    print("[INFO] Loaded calibration")
    print("K_rgb =\n", K_rgb)
    print("D_rgb =", D_rgb.reshape(-1))
    print("K_ir =\n", K_ir)
    print("D_ir =", D_ir.reshape(-1))
    print("R_rgb_from_ir =\n", R)
    print("T_rgb_from_ir =", T.reshape(-1))
    print("[INFO] Output folder:", OUT_DIR)

    # OpenNI depth
    openni2.initialize(DIST_PATH)
    dev = openni2.Device.open_any()
    depth_stream = dev.create_stream(openni2.SENSOR_DEPTH)

    try:
        depth_stream.set_mirroring_enabled(False)
        print("[INFO] depth mirror disabled")
    except Exception as e:
        print("[WARN] cannot set depth mirror:", e)

    depth_stream.start()

    # RGB
    rgb_cap = cv2.VideoCapture(RGB_CAMERA_INDEX, cv2.CAP_DSHOW)
    if not rgb_cap.isOpened():
        raise RuntimeError(f"Cannot open RGB camera index {RGB_CAMERA_INDEX}")

    rgb_cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    rgb_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    actual_w = int(rgb_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(rgb_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] RGB actual size: {actual_w} x {actual_h}")

    save_id = 0

    cv2.namedWindow("RGB", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Aligned Depth", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Overlay", cv2.WINDOW_NORMAL)

    print("\n[USAGE]")
    print("  s: 保存当前彩色点云为 frame_xxx.ply")
    print("  v: 保存当前彩色点云并打开 3D 窗口预览")
    print("  q: 退出")
    print("\n[采集建议]")
    print("  离线 ICP 融合时，每移动 5~10 cm 保存一帧，保证相邻帧重叠 > 60%。")
    print("  不要快速移动，不要只拍白墙，画面里要有桌角、箱子、椅子等几何结构。")
    print("  如果保存失败，先点一下 OpenCV 显示窗口，让窗口获得键盘焦点。\n")

    while True:
        # ---------- RGB ----------
        ret, rgb = rgb_cap.read()
        if not ret or rgb is None:
            print("[WARN] failed to read RGB")
            continue

        rgb = cv2.resize(rgb, (WIDTH, HEIGHT))

        if FLIP_RGB_LR:
            rgb = cv2.flip(rgb, 1)

        # ---------- Depth ----------
        depth_frame = depth_stream.read_frame()
        depth_data = depth_frame.get_buffer_as_uint16()
        depth = np.frombuffer(depth_data, dtype=np.uint16).copy()

        if depth.size != WIDTH * HEIGHT:
            print("[WARN] unexpected depth size:", depth.size)
            continue

        depth = depth.reshape((HEIGHT, WIDTH))

        if FLIP_DEPTH_LR:
            depth = cv2.flip(depth, 1)

        # ---------- Align depth to RGB ----------
        aligned_depth = align_depth_to_rgb(
            depth_mm=depth,
            K_ir=K_ir,
            D_ir=D_ir,
            K_rgb=K_rgb,
            D_rgb=D_rgb,
            R=R,
            T=T,
            out_size=(WIDTH, HEIGHT)
        )

        depth_color = depth_to_colormap(aligned_depth)
        overlay = cv2.addWeighted(rgb, 0.65, depth_color, 0.35, 0)

        valid_count = int(np.count_nonzero(aligned_depth))
        cv2.putText(
            overlay,
            f"valid depth pixels: {valid_count}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            overlay,
            f"save id: {save_id:03d}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.imshow("RGB", rgb)
        cv2.imshow("Aligned Depth", depth_color)
        cv2.imshow("Overlay", overlay)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key in [ord("s"), ord("v")]:
            pcd = rgbd_to_color_pointcloud(rgb, aligned_depth, K_rgb, D_rgb)

            if pcd is None or pcd.is_empty():
                print("[WARN] empty point cloud, not saved")
                continue

            out_path = OUT_DIR / f"frame_{save_id:03d}.ply"
            ok = o3d.io.write_point_cloud(str(out_path), pcd)

            print(
                f"[SAVE] {out_path}, ok={ok}, "
                f"points={np.asarray(pcd.points).shape[0]}"
            )

            save_id += 1

            if key == ord("v"):
                coord = o3d.geometry.TriangleMesh.create_coordinate_frame(
                    size=0.3,
                    origin=[0, 0, 0]
                )

                o3d.visualization.draw_geometries(
                    [pcd, coord],
                    window_name="Current Color Point Cloud",
                    width=1280,
                    height=720
                )

    depth_stream.stop()
    openni2.unload()
    rgb_cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()