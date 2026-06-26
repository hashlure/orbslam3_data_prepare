from openni import openni2
import cv2
import numpy as np
import json


DIST_PATH = r"E:\arbbec\OpenNI_2.3.0.66\Windows\SDK\x64\Redist"
CALIB_JSON = "rgb_ir_stereo_filter_report.json"

RGB_CAMERA_INDEX = 1
WIDTH = 640
HEIGHT = 480

FLIP_DEPTH_LR = False
FLIP_RGB_LR = False


def load_calib(path):
    data = json.load(open(path, "r", encoding="utf-8"))

    K_ir = np.array(data["K_ir"], dtype=np.float64)
    D_ir = np.array(data["D_ir"], dtype=np.float64).reshape(1, -1)

    K_rgb = np.array(data["K_rgb"], dtype=np.float64)
    D_rgb = np.array(data["D_rgb"], dtype=np.float64).reshape(1, -1)

    R = np.array(data["R_rgb_from_ir"], dtype=np.float64)
    T = np.array(data["T_rgb_from_ir"], dtype=np.float64).reshape(3, 1)

    return K_ir, D_ir, K_rgb, D_rgb, R, T


def align_depth_to_rgb(depth_mm, K_ir, K_rgb, R, T, out_size=(640, 480)):
    """
    简化版：先不处理畸变，只用针孔模型。
    如果效果接近，再进一步加入 undistortPoints。
    """
    h, w = depth_mm.shape
    out_w, out_h = out_size

    aligned = np.zeros((out_h, out_w), dtype=np.uint16)

    fx_d, fy_d = K_ir[0, 0], K_ir[1, 1]
    cx_d, cy_d = K_ir[0, 2], K_ir[1, 2]

    fx_c, fy_c = K_rgb[0, 0], K_rgb[1, 1]
    cx_c, cy_c = K_rgb[0, 2], K_rgb[1, 2]

    # 生成所有 depth 像素坐标
    v_coords, u_coords = np.indices((h, w))

    z = depth_mm.astype(np.float64) / 1000.0
    valid = z > 0

    u = u_coords[valid].astype(np.float64)
    v = v_coords[valid].astype(np.float64)
    z_valid = z[valid]

    # depth 像素 -> depth/IR 相机坐标
    x = (u - cx_d) * z_valid / fx_d
    y = (v - cy_d) * z_valid / fy_d

    pts_d = np.vstack((x, y, z_valid))  # 3 x N

    # depth/IR 坐标 -> RGB 坐标
    pts_c = R @ pts_d + T

    X = pts_c[0, :]
    Y = pts_c[1, :]
    Z = pts_c[2, :]

    valid2 = Z > 0

    X = X[valid2]
    Y = Y[valid2]
    Z = Z[valid2]
    z_mm_valid = (z_valid[valid2] * 1000.0).astype(np.uint16)

    # RGB 坐标 -> RGB 像素
    uc = np.round(fx_c * X / Z + cx_c).astype(np.int32)
    vc = np.round(fy_c * Y / Z + cy_c).astype(np.int32)

    inside = (uc >= 0) & (uc < out_w) & (vc >= 0) & (vc < out_h)

    uc = uc[inside]
    vc = vc[inside]
    z_mm_valid = z_mm_valid[inside]

    # z-buffer：同一个 RGB 像素多个 depth 点时，保留更近的
    for xpix, ypix, zpix in zip(uc, vc, z_mm_valid):
        old = aligned[ypix, xpix]
        if old == 0 or zpix < old:
            aligned[ypix, xpix] = zpix

    return aligned


def depth_to_color(depth_mm, max_mm=4000):
    depth = np.clip(depth_mm, 0, max_mm).astype(np.float32)
    vis = (depth / max_mm * 255).astype(np.uint8)
    color = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    color[depth_mm == 0] = (0, 0, 0)
    return color


def make_overlay(rgb, aligned_depth):
    depth_color = depth_to_color(aligned_depth)
    overlay = cv2.addWeighted(rgb, 0.65, depth_color, 0.35, 0)
    return overlay


def main():
    K_ir, D_ir, K_rgb, D_rgb, R, T = load_calib(CALIB_JSON)

    print("[INFO] K_ir:")
    print(K_ir)
    print("[INFO] K_rgb:")
    print(K_rgb)
    print("[INFO] R:")
    print(R)
    print("[INFO] T:")
    print(T.reshape(-1))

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
        raise RuntimeError("Cannot open RGB camera.")

    rgb_cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    rgb_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    print("[USAGE] q 退出")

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

        depth_raw_color = depth_to_color(depth)
        aligned_color = depth_to_color(aligned_depth)
        overlay = make_overlay(rgb, aligned_depth)

        cv2.imshow("RGB", rgb)
        cv2.imshow("Raw Depth", depth_raw_color)
        cv2.imshow("Aligned Depth", aligned_color)
        cv2.imshow("RGB + Aligned Depth", overlay)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    depth_stream.stop()
    openni2.unload()
    rgb_cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()