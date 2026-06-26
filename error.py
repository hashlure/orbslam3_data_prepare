import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default="astra_rgb_calib.report.json")
    parser.add_argument("--out", default="calib_imgs_filtered1")
    parser.add_argument("--max-error", type=float, default=1.0)
    args = parser.parse_args()

    report_path = Path(args.report)
    report = json.load(open(report_path, "r", encoding="utf-8"))

    used_images = report["used_images"]
    errors = report["per_view_errors_px"]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    kept = 0
    dropped = 0
    missing = 0

    for img_path_str, err in zip(used_images, errors):
        img_path = Path(img_path_str)

        if not img_path.exists():
            print(f"[MISS] {err:.3f} px  {img_path}")
            missing += 1
            continue

        if err <= args.max_error:
            dst = out_dir / img_path.name

            # 防止源文件和目标文件是同一个
            if img_path.resolve() == dst.resolve():
                print(f"[SKIP SAME] {err:.3f} px  {img_path}")
                kept += 1
                continue

            shutil.copy2(img_path, dst)
            print(f"[KEEP] {err:.3f} px  {img_path}")
            kept += 1
        else:
            print(f"[DROP] {err:.3f} px  {img_path}")
            dropped += 1

    print("\n========== Summary ==========")
    print(f"Kept:    {kept}")
    print(f"Dropped: {dropped}")
    print(f"Missing: {missing}")
    print(f"Output:  {out_dir}")


if __name__ == "__main__":
    main()