from openni import openni2
import cv2
import numpy as np
import open3d as o3d
import yaml


# =======================
# 路径与参数
# =======================
DIST_PATH = r"E:\arbbec\OpenNI_2.3.0.66\Windows\SDK\x64\Redist"
CALIB_YAML = r"D:\CS231N\orbberc\3d\rgb_ir_stereo_calib.yaml"

RGB_CAMERA_INDEX = 1

WIDTH = 640
HEIGHT = 480

# 根据你之前实际情况设置
FLIP_DEPTH_LR = False
FLIP_RGB_LR = False

MIN_DEPTH_M = 0.25
MAX_DEPTH_M = 4.0

VOXEL_SIZE = 0.005   # 点云下采样体素，单位 m；0.005=5mm


def load_calib(path):
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    K_ir = np.array(data["ir_depth_camera"]["camera_matrix"], dtype=np.float64)
    D_ir = np.array(data["ir_depth_camera"]["distortion_coefficients"], dtype=np.float64).reshape(1, -1)

    K_rgb = np.array(data["rgb_camera"]["camera_matrix"], dtype=np.float64)
    D_rgb = np.array(data["rgb_camera"]["distortion_coefficients"], dtype=np.float64).reshape(1, -1)

    R = np.array(data["extrinsic"]["R_rgb_from_ir"], dtype=np.float64)
    T = np.array(data["extrinsic"]["T_rgb_from_ir"], dtype=np.float64).reshape(3, 1)

    return K_ir, D_ir, K_rgb, D_rgb, R, T


def align_depth_to_rgb(depth_mm, K_ir, K_rgb, R, T, out_size=(640, 480)):
    """
    raw depth 是 IR/depth 像素坐标系；
    输出 aligned_depth 是 RGB 像素坐标系。
    """
    h, w = depth_mm.shape
    out_w, out_h = out_size

    aligned = np.zeros((out_h, out_w), dtype=np.uint16)

    fx_d, fy_d = K_ir[0, 0], K_ir[1, 1]
    cx_d, cy_d = K_ir[0, 2], K_ir[1, 2]

    fx_c, fy_c = K_rgb[0, 0], K_rgb[1, 1]
    cx_c, cy_c = K_rgb[0, 2], K_rgb[1, 2]

    vv, uu = np.indices((h, w))

    z = depth_mm.astype(np.float64) / 1000.0
    valid = (z > MIN_DEPTH_M) & (z < MAX_DEPTH_M)

    u = uu[valid].astype(np.float64)
    v = vv[valid].astype(np.float64)
    z_valid = z[valid]

    # depth 像素 -> IR/depth 相机坐标
    x = (u - cx_d) * z_valid / fx_d
    y = (v - cy_d) * z_valid / fy_d

    pts_ir = np.vstack((x, y, z_valid))  # 3 x N

    # IR/depth 坐标 -> RGB 相机坐标
    pts_rgb = R @ pts_ir + T

    X = pts_rgb[0, :]
    Y = pts_rgb[1, :]
    Z = pts_rgb[2, :]

    valid_z = Z > 0
    X = X[valid_z]
    Y = Y[valid_z]
    Z = Z[valid_z]

    z_mm_rgb = (Z * 1000.0).astype(np.uint16)

    # RGB 相机坐标 -> RGB 像素
    uc = np.round(fx_c * X / Z + cx_c).astype(np.int32)
    vc = np.round(fy_c * Y / Z + cy_c).astype(np.int32)

    inside = (uc >= 0) & (uc < out_w) & (vc >= 0) & (vc < out_h)

    uc = uc[inside]
    vc = vc[inside]
    z_mm_rgb = z_mm_rgb[inside]

    # z-buffer：多个 depth 点投到同一个 RGB 像素时，保留更近的
    for xpix, ypix, zpix in zip(uc, vc, z_mm_rgb):
        old = aligned[ypix, xpix]
        if old == 0 or zpix < old:
            aligned[ypix, xpix] = zpix

    return aligned


def rgbd_to_pointcloud(rgb_bgr, aligned_depth_mm, K_rgb):
    """
    aligned_depth 已经在 RGB 像素坐标系下，所以用 K_rgb 反投影。
    """
    fx = K_rgb[0, 0]
    fy = K_rgb[1, 1]
    cx = K_rgb[0, 2]
    cy = K_rgb[1, 2]

    h, w = aligned_depth_mm.shape
    vv, uu = np.indices((h, w))

    z = aligned_depth_mm.astype(np.float64) / 1000.0
    valid = (z > MIN_DEPTH_M) & (z < MAX_DEPTH_M)

    u = uu[valid].astype(np.float64)
    v = vv[valid].astype(np.float64)
    z_valid = z[valid]

    x = (u - cx) * z_valid / fx
    y = (v - cy) * z_valid / fy

    points = np.stack([x, y, z_valid], axis=1)

    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    colors = rgb[valid].astype(np.float64) / 255.0

    return points, colors


def make_open3d_cloud(points, colors):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors)

    # 下采样，让显示更流畅
    if VOXEL_SIZE is not None and VOXEL_SIZE > 0:
        pcd = pcd.voxel_down_sample(voxel_size=VOXEL_SIZE)

    return pcd


def main():
    K_ir, D_ir, K_rgb, D_rgb, R, T = load_calib(CALIB_YAML)

    print("[INFO] Loaded calibration.")
    print("K_rgb =\n", K_rgb)
    print("K_ir =\n", K_ir)
    print("R =\n", R)
    print("T =", T.reshape(-1))

    # depth
    openni2.initialize(DIST_PATH)
    dev = openni2.Device.open_any()

    depth_stream = dev.create_stream(openni2.SENSOR_DEPTH)

    try:
        depth_stream.set_mirroring_enabled(False)
    except Exception:
        pass

    depth_stream.start()

    # RGB
    rgb_cap = cv2.VideoCapture(RGB_CAMERA_INDEX, cv2.CAP_DSHOW)
    if not rgb_cap.isOpened():
        raise RuntimeError(f"Cannot open RGB camera index {RGB_CAMERA_INDEX}")

    rgb_cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    rgb_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    print("\n[USAGE]")
    print("  s: 抓取当前帧，生成并显示 3D 点云")
    print("  q: 退出")

    while True:
        ret, rgb = rgb_cap.read()
        if not ret or rgb is None:
            continue

        rgb = cv2.resize(rgb, (WIDTH, HEIGHT))

        if FLIP_RGB_LR:
            rgb = cv2.flip(rgb, 1)

        depth_frame = depth_stream.read_frame()
        depth_data = depth_frame.get_buffer_as_uint16()
        depth = np.frombuffer(depth_data, dtype=np.uint16).copy().reshape((HEIGHT, WIDTH))

        if FLIP_DEPTH_LR:
            depth = cv2.flip(depth, 1)

        aligned_depth = align_depth_to_rgb(depth, K_ir, K_rgb, R, T, (WIDTH, HEIGHT))

        # 可视化 aligned depth
        depth_vis = np.clip(aligned_depth, 0, 4000).astype(np.float32)
        depth_vis = (depth_vis / 4000.0 * 255).astype(np.uint8)
        depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
        depth_vis[aligned_depth == 0] = (0, 0, 0)

        overlay = cv2.addWeighted(rgb, 0.65, depth_vis, 0.35, 0)

        cv2.imshow("RGB", rgb)
        cv2.imshow("Aligned Depth", depth_vis)
        cv2.imshow("Overlay", overlay)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("s"):
            points, colors = rgbd_to_pointcloud(rgb, aligned_depth, K_rgb)
            print("[INFO] raw points:", len(points))

            if len(points) == 0:
                print("[WARN] no valid points")
                continue

            pcd = make_open3d_cloud(points, colors)
            print("[INFO] display points:", np.asarray(pcd.points).shape[0])

            # 加一个坐标系，红 X，绿 Y，蓝 Z
            coord = o3d.geometry.TriangleMesh.create_coordinate_frame(
                size=0.3,
                origin=[0, 0, 0]
            )

            o3d.io.write_point_cloud("astra_rgbd_cloud.ply", pcd)
            print("[SAVE] astra_rgbd_cloud.ply")

            o3d.visualization.draw_geometries(
                [pcd, coord],
                window_name="Astra RGB-D Point Cloud",
                width=1280,
                height=720
            )

    depth_stream.stop()
    openni2.unload()
    rgb_cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()