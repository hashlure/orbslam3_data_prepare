from openni import openni2
import numpy as np
import cv2
from pathlib import Path

# =============== 参数区 ===============
DIST_PATH = r"E:\arbbec\OpenNI_2.3.0.66\Windows\SDK\x64\Redist"

RGB_CAMERA_INDEX = 1
WIDTH = 640
HEIGHT = 480

OUT_DIR = Path("rgb_ir_pairs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 你的棋盘格：11 x 8 方格，所以内部角点是 10 x 7
PATTERN_SIZE = (10, 7)

# 如果 IR 或 RGB 左右镜像，后面要保持和运行时一致
FLIP_IR_LR = False
FLIP_RGB_LR = False

# =============== 初始化 OpenNI IR ===============
openni2.initialize(DIST_PATH)
dev = openni2.Device.open_any()

ir_stream = dev.create_stream(openni2.SENSOR_IR)

try:
    ir_stream.set_mirroring_enabled(False)
    print("[INFO] IR mirror disabled.")
except Exception as e:
    print("[WARN] Cannot set IR mirror:", e)

ir_stream.start()
print("[INFO] IR stream started.")

# =============== 初始化 RGB ===============
rgb_cap = cv2.VideoCapture(RGB_CAMERA_INDEX, cv2.CAP_DSHOW)
if not rgb_cap.isOpened():
    raise RuntimeError(f"Cannot open RGB camera index {RGB_CAMERA_INDEX}")

rgb_cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
rgb_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

print("[INFO] RGB stream started.")
print("[USAGE]")
print("  s / SPACE: 保存当前 RGB-IR 图片对")
print("  q / ESC  : 退出")
print("保存时尽量让 RGB 和 IR 都能检测到棋盘格。")

idx = 0

while True:
    # ---------- RGB ----------
    ret, rgb = rgb_cap.read()
    if not ret or rgb is None:
        print("[WARN] Failed to read RGB.")
        continue

    rgb = cv2.resize(rgb, (WIDTH, HEIGHT))
    if FLIP_RGB_LR:
        rgb = cv2.flip(rgb, 1)

    # ---------- IR ----------
    ir_frame = ir_stream.read_frame()
    ir_data = ir_frame.get_buffer_as_uint16()
    ir = np.frombuffer(ir_data, dtype=np.uint16).copy()

    if ir.size != WIDTH * HEIGHT:
        print("[WARN] Unexpected IR size:", ir.size)
        continue

    ir = ir.reshape((HEIGHT, WIDTH))

    if FLIP_IR_LR:
        ir = cv2.flip(ir, 1)

    # IR 可视化
    ir_vis = cv2.normalize(ir, None, 0, 255, cv2.NORM_MINMAX)
    ir_vis = ir_vis.astype(np.uint8)

    # 尝试检测角点，方便采集时判断
    rgb_gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    ok_rgb, corners_rgb = cv2.findChessboardCorners(rgb_gray, PATTERN_SIZE)
    ok_ir, corners_ir = cv2.findChessboardCorners(ir_vis, PATTERN_SIZE)

    rgb_show = rgb.copy()
    ir_show = cv2.cvtColor(ir_vis, cv2.COLOR_GRAY2BGR)

    if ok_rgb:
        cv2.drawChessboardCorners(rgb_show, PATTERN_SIZE, corners_rgb, ok_rgb)
    if ok_ir:
        cv2.drawChessboardCorners(ir_show, PATTERN_SIZE, corners_ir, ok_ir)

    status = f"RGB: {'FOUND' if ok_rgb else 'NO'} | IR: {'FOUND' if ok_ir else 'NO'} | saved={idx}"
    cv2.putText(rgb_show, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0) if ok_rgb and ok_ir else (0, 0, 255), 2)

    cv2.imshow("RGB", rgb_show)
    cv2.imshow("IR", ir_show)

    key = cv2.waitKey(1) & 0xFF

    if key in [ord("q"), 27]:
        break

    if key in [ord("s"), ord(" ")]:
        if ok_rgb and ok_ir:
            rgb_path = OUT_DIR / f"rgb_{idx:03d}.png"
            ir_path = OUT_DIR / f"ir_{idx:03d}.png"

            cv2.imwrite(str(rgb_path), rgb)
            cv2.imwrite(str(ir_path), ir_vis)

            print(f"[SAVE] {rgb_path}  {ir_path}")
            idx += 1
        else:
            print("[SKIP] RGB 和 IR 必须都检测到棋盘格再保存。")

ir_stream.stop()
openni2.unload()
rgb_cap.release()
cv2.destroyssssssAllWindows()