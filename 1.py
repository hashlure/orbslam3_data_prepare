from openni import openni2
import numpy as np
import cv2
import time

DIST_PATH = r"E:\arbbec\OpenNI_2.3.0.66\Windows\SDK\x64\Redist"

WIDTH = 640
HEIGHT = 480

openni2.initialize(DIST_PATH)

dev = openni2.Device.open_any()
print("Device opened.")

# =========================
# depth stream
# =========================
depth_stream = dev.create_stream(openni2.SENSOR_DEPTH)

try:
    depth_stream.set_mirroring_enabled(False)
    print("Depth mirror disabled.")
except Exception as e:
    print("Cannot disable depth mirror:", e)

depth_stream.start()
print("Depth stream started.")

# =========================
# color stream
# =========================
color_stream = None
try:
    color_stream = dev.create_stream(openni2.SENSOR_COLOR)

    try:
        color_stream.set_mirroring_enabled(False)
        print("Color mirror disabled.")
    except Exception as e:
        print("Cannot disable color mirror:", e)

    color_stream.start()
    print("Color stream started.")
except Exception as e:
    print("Color stream failed:", e)
    color_stream = None

print("Press q to quit.")

while True:
    # ---------- depth ----------
    depth_frame = depth_stream.read_frame()
    depth_data = depth_frame.get_buffer_as_uint16()
    depth = np.frombuffer(depth_data, dtype=np.uint16).copy()

    # 防止尺寸不一致导致崩溃
    if depth.size != WIDTH * HEIGHT:
        print("Unexpected depth size:", depth.size)
        continue

    depth = depth.reshape((HEIGHT, WIDTH))

    depth_vis = np.clip(depth, 0, 4000).astype(np.float32)
    depth_vis = (depth_vis / 4000.0 * 255).astype(np.uint8)
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

    cv2.imshow("OpenNI Depth", depth_vis)

    # ---------- color ----------
    if color_stream is not None:
        color_frame = color_stream.read_frame()
        color_data = color_frame.get_buffer_as_uint8()
        color = np.frombuffer(color_data, dtype=np.uint8).copy()

        # 打印一次尺寸，看看 OpenNI color 实际是什么格式
        expected_rgb = WIDTH * HEIGHT * 3
        expected_gray = WIDTH * HEIGHT

        if color.size == expected_rgb:
            color = color.reshape((HEIGHT, WIDTH, 3))

            # OpenNI color 常见是 RGB，OpenCV 显示需要转 BGR
            color_bgr = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
            cv2.imshow("OpenNI Color", color_bgr)

        elif color.size == expected_gray:
            color = color.reshape((HEIGHT, WIDTH))
            cv2.imshow("OpenNI Color Gray", color)

        else:
            print("Unexpected color buffer size:", color.size)
            time.sleep(0.1)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

depth_stream.stop()
if color_stream is not None:
    color_stream.stop()

openni2.unload()
cv2.destroyAllWindows()