from openni import openni2
import numpy as np
import cv2
from pathlib import Path


# =========================
# 1. 参数区：按你的实际路径改
# =========================
DIST_PATH = r"E:\arbbec\OpenNI_2.3.0.66\Windows\SDK\x64\Redist"
CALIB_PATH = r"D:\CS231N\orbberc\astra_rgb_calib.opencv.yaml"

RGB_CAMERA_INDEX = 1
WIDTH = 640
HEIGHT = 480

# 深度可视化范围，单位 mm
DEPTH_VIS_MAX_MM = 4000


# =========================
# 2. 读取 OpenCV YAML 内参
# =========================
def load_opencv_calib(yaml_path):
    fs = cv2.FileStorage(str(yaml_path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise RuntimeError(f"Cannot open calibration file: {yaml_path}")

    K = fs.getNode("camera_matrix").mat()
    D = fs.getNode("distortion_coefficients").mat()
    fs.release()

    if K is None or D is None:
        raise RuntimeError("Cannot find camera_matrix or distortion_coefficients in yaml.")

    return K, D


# =========================
# 3. depth 图可视化
# =========================
def depth_to_colormap(depth_mm):
    depth = depth_mm.astype(np.float32)

    # 无效深度设为 0
    valid = depth > 0

    depth_clipped = np.clip(depth, 0, DEPTH_VIS_MAX_MM)
    depth_vis = (depth_clipped / DEPTH_VIS_MAX_MM * 255).astype(np.uint8)

    color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

    # 无效深度显示为黑色
    color[~valid] = (0, 0, 0)

    return color


# =========================
# 4. 做 RGB-depth 边缘叠加
# =========================
def make_alignment_overlay(rgb_frame, depth_mm):
    rgb_gray = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2GRAY)

    # RGB 边缘
    rgb_edges = cv2.Canny(rgb_gray, 80, 160)

    # Depth 边缘：先把深度归一化，再做边缘
    depth_valid = depth_mm.copy()
    depth_valid[depth_valid == 0] = DEPTH_VIS_MAX_MM
    depth_norm = np.clip(depth_valid, 0, DEPTH_VIS_MAX_MM)
    depth_norm = (depth_norm.astype(np.float32) / DEPTH_VIS_MAX_MM * 255).astype(np.uint8)
    depth_edges = cv2.Canny(depth_norm, 30, 100)

    overlay = rgb_frame.copy()

    # RGB 边缘画绿色
    overlay[rgb_edges > 0] = (0, 255, 0)

    # Depth 边缘画红色
    overlay[depth_edges > 0] = (0, 0, 255)

    return overlay


# =========================
# 5. 用 RGB 内参反投影
#    前提：depth 已经对齐到 RGB
# =========================
def pixel_depth_to_camera(u, v, depth_mm, K):
    z = depth_mm / 1000.0  # mm -> m

    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    return np.array([x, y, z], dtype=np.float32)


# =========================
# 6. 鼠标点击回调
# =========================
class MouseInspector:
    def __init__(self, K):
        self.K = K
        self.depth_mm = None
        self.rgb = None

    def update(self, rgb, depth_mm):
        self.rgb = rgb
        self.depth_mm = depth_mm

    def on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if self.depth_mm is None:
            return

        h, w = self.depth_mm.shape[:2]
        if x < 0 or x >= w or y < 0 or y >= h:
            return

        # 不要只取单点，取 7x7 窗口中值，减少飞点影响
        r = 3
        x0 = max(0, x - r)
        x1 = min(w, x + r + 1)
        y0 = max(0, y - r)
        y1 = min(h, y + r + 1)

        patch = self.depth_mm[y0:y1, x0:x1]
        valid = patch[patch > 0]

        if len(valid) == 0:
            print(f"[CLICK] pixel=({x},{y}) depth invalid")
            return

        z_mm = float(np.median(valid))
        p_cam = pixel_depth_to_camera(x, y, z_mm, self.K)

        print(
            f"[CLICK] pixel=({x},{y}) "
            f"depth={z_mm:.1f} mm | "
            f"camera XYZ=({p_cam[0]:.4f}, {p_cam[1]:.4f}, {p_cam[2]:.4f}) m"
        )


def main():
    # =========================
    # 读取 RGB 内参
    # =========================
    K, D = load_opencv_calib(CALIB_PATH)
    print("[INFO] Loaded RGB calibration:")
    print("K =")
    print(K)
    print("D =", D.reshape(-1))

    # =========================
    # 初始化 OpenNI depth
    # =========================
    openni2.initialize(DIST_PATH)

    dev = openni2.Device.open_any()

    # 尝试打开 depth-to-color registration
    # 不同 openni2 Python 包接口可能不同，所以加 try
    try:
        dev.set_image_registration_mode(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR)
        print("[INFO] Try set OpenNI registration: DEPTH_TO_COLOR")
    except Exception as e:
        print("[WARN] Cannot set OpenNI registration by Python API:")
        print("       ", e)
        print("       仍然可以继续测试，但必须通过叠加图判断是否对齐。")

    depth_stream = dev.create_stream(openni2.SENSOR_DEPTH)
    depth_stream.start()

    # =========================
    # 初始化 RGB
    # =========================
    rgb_cap = cv2.VideoCapture(RGB_CAMERA_INDEX, cv2.CAP_DSHOW)
    if not rgb_cap.isOpened():
        raise RuntimeError(f"Cannot open RGB camera index {RGB_CAMERA_INDEX}")

    rgb_cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    rgb_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    actual_w = int(rgb_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(rgb_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] RGB camera actual size: {actual_w} x {actual_h}")

    inspector = MouseInspector(K)

    cv2.namedWindow("RGB")
    cv2.namedWindow("Depth Color")
    cv2.namedWindow("Alignment Overlay: green=RGB edges, red=Depth edges")
    cv2.setMouseCallback("RGB", inspector.on_mouse)

    print("\n[USAGE]")
    print("  鼠标左键点击 RGB 图：输出该点 depth 和相机坐标 XYZ")
    print("  q：退出")
    print("\n[CHECK]")
    print("  看 Overlay 窗口：绿色 RGB 边缘和红色 depth 边缘越重合，说明 RGB-depth 越对齐。")
    print("  如果红绿边缘整体错开，说明不能直接用 RGB 像素去取 depth。\n")

    while True:
        # 读取 RGB
        ret, rgb_frame = rgb_cap.read()
        if not ret or rgb_frame is None:
            print("[WARN] Failed to read RGB frame.")
            continue

        rgb_frame = cv2.resize(rgb_frame, (WIDTH, HEIGHT))

        # 读取 depth
        depth_frame = depth_stream.read_frame()
        depth_data = depth_frame.get_buffer_as_uint16()
        depth_array = np.frombuffer(depth_data, dtype=np.uint16).copy()
        depth_array = depth_array.reshape((HEIGHT, WIDTH))
        depth_array = cv2.flip(depth_array, 1)
        inspector.update(rgb_frame, depth_array)

        depth_color = depth_to_colormap(depth_array)
        overlay = make_alignment_overlay(rgb_frame, depth_array)

        # 显示中心点 depth，方便快速判断
        cx_i = int(K[0, 2])
        cy_i = int(K[1, 2])
        if 0 <= cx_i < WIDTH and 0 <= cy_i < HEIGHT:
            center_depth = depth_array[cy_i, cx_i]
            cv2.circle(rgb_frame, (cx_i, cy_i), 5, (0, 255, 255), -1)
            cv2.putText(
                rgb_frame,
                f"center depth: {center_depth} mm",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow("RGB", rgb_frame)
        cv2.imshow("Depth Color", depth_color)
        cv2.imshow("Alignment Overlay: green=RGB edges, red=Depth edges", overlay)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    depth_stream.stop()
    openni2.unload()
    rgb_cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()