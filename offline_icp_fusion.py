import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d


def load_point_clouds(input_dir, pattern="frame_*.ply"):
    input_dir = Path(input_dir)
    files = sorted(input_dir.glob(pattern))

    if len(files) == 0:
        raise RuntimeError(f"No point clouds found in {input_dir} with pattern {pattern}")

    pcds = []
    for f in files:
        pcd = o3d.io.read_point_cloud(str(f))

        if pcd.is_empty():
            print(f"[WARN] Empty point cloud: {f}")
            continue

        pcd.remove_non_finite_points()
        pcds.append((f, pcd))
        print(f"[LOAD] {f.name}, points={np.asarray(pcd.points).shape[0]}")

    if len(pcds) < 2:
        raise RuntimeError("Need at least 2 valid point clouds for ICP fusion.")

    return pcds


def preprocess_point_cloud(pcd, voxel_size):
    """
    下采样 + 法向量估计。
    点到平面 ICP 需要 normal。
    Open3D 的 voxel_down_sample 会用体素网格下采样点云，并平均颜色/法向量。
    """
    pcd_down = pcd.voxel_down_sample(voxel_size)

    # 删除一些孤立噪点，防止 ICP 被飞点影响
    if np.asarray(pcd_down.points).shape[0] > 50:
        pcd_down, _ = pcd_down.remove_statistical_outlier(
            nb_neighbors=20,
            std_ratio=2.0
        )

    radius_normal = voxel_size * 3.0
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius_normal,
            max_nn=30
        )
    )

    return pcd_down


def run_pairwise_icp(source, target, voxel_size, init=np.eye(4)):
    """
    source: 当前帧
    target: 前一帧或者全局参考帧

    返回 transformation:
        target_points ≈ transformation @ source_points

    也就是说，它把 source 变换到 target 坐标系。
    """

    source_down = preprocess_point_cloud(source, voxel_size)
    target_down = preprocess_point_cloud(target, voxel_size)

    # 第一阶段：粗 ICP，允许较大匹配距离
    max_corr_coarse = voxel_size * 8.0

    result_coarse = o3d.pipelines.registration.registration_icp(
        source_down,
        target_down,
        max_corr_coarse,
        init,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=80
        )
    )

    # 第二阶段：细 ICP，收紧匹配距离
    max_corr_fine = voxel_size * 3.0

    result_fine = o3d.pipelines.registration.registration_icp(
        source_down,
        target_down,
        max_corr_fine,
        result_coarse.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=50
        )
    )

    return result_fine


def transform_copy(pcd, T):
    pcd_new = o3d.geometry.PointCloud(pcd)
    pcd_new.transform(T)
    return pcd_new


def fuse_incremental_icp(
    pcds_with_files,
    voxel_size=0.015,
    final_voxel_size=0.01,
    min_fitness=0.25,
    max_rmse=0.08,
    use_previous_as_target=True,
):
    """
    顺序式 ICP 融合。

    world 坐标系定义为 frame_000 的相机坐标系。

    对第 i 帧：
        ICP 估计 T_{i-1 <- i}
        累乘得到 T_{world <- i}

    然后把 frame_i 变换到 world 坐标系。
    """

    files = [x[0] for x in pcds_with_files]
    raw_pcds = [x[1] for x in pcds_with_files]

    n = len(raw_pcds)

    # 每一帧到 world 的位姿
    T_world_from_cam = [np.eye(4)]

    # 初始化融合结果：第 0 帧作为世界坐标系
    global_pcd = o3d.geometry.PointCloud(raw_pcds[0])
    global_pcd = global_pcd.voxel_down_sample(final_voxel_size)

    accepted_frames = [0]
    rejected_frames = []

    print("\n========== ICP Fusion ==========")
    print(f"[WORLD] frame 0 = {files[0].name}")

    for i in range(1, n):
        source = raw_pcds[i]

        if use_previous_as_target:
            target = raw_pcds[i - 1]
            target_name = files[i - 1].name
        else:
            target = global_pcd
            target_name = "global_cloud"

        print(f"\n[ICP] source={files[i].name} -> target={target_name}")

        # 当前帧到上一帧的初始值：单位阵
        # 因为相邻关键帧间运动应该较小
        init = np.eye(4)

        result = run_pairwise_icp(
            source=source,
            target=target,
            voxel_size=voxel_size,
            init=init
        )

        T_target_from_source = result.transformation
        fitness = result.fitness
        rmse = result.inlier_rmse

        print(f"  fitness = {fitness:.4f}")
        print(f"  rmse    = {rmse:.4f} m")
        print("  T_target_from_source =")
        print(T_target_from_source)

        # 简单质量门控
        if fitness < min_fitness or rmse > max_rmse:
            print(f"  [REJECT] fitness/rmse not good enough.")
            rejected_frames.append({
                "idx": i,
                "file": files[i].name,
                "fitness": float(fitness),
                "rmse": float(rmse),
                "T_target_from_source": T_target_from_source.tolist(),
            })

            # 保守处理：不给这一帧加入全局地图
            # 但为了后续还能继续，我们暂时复制上一帧位姿
            T_world_from_cam.append(T_world_from_cam[-1].copy())
            continue

        if use_previous_as_target:
            # T_world_i = T_world_{i-1} @ T_{i-1 <- i}
            T_world_i = T_world_from_cam[i - 1] @ T_target_from_source
        else:
            # 如果 target 是 global_cloud，则 T_target_from_source 已经近似是 world <- i
            T_world_i = T_target_from_source

        T_world_from_cam.append(T_world_i)

        transformed = transform_copy(source, T_world_i)

        # 下采样后加入全局
        transformed_down = transformed.voxel_down_sample(final_voxel_size)
        global_pcd += transformed_down

        # 每次融合后再下采样，防止点数爆炸
        global_pcd = global_pcd.voxel_down_sample(final_voxel_size)

        accepted_frames.append(i)

        print(f"  [ACCEPT] global points={np.asarray(global_pcd.points).shape[0]}")

    print("\n========== Fusion Summary ==========")
    print("Accepted frames:", accepted_frames)
    print("Rejected frames:", [x["idx"] for x in rejected_frames])

    # 最后去一次离群点
    if np.asarray(global_pcd.points).shape[0] > 100:
        global_pcd, _ = global_pcd.remove_statistical_outlier(
            nb_neighbors=30,
            std_ratio=2.0
        )

    return global_pcd, T_world_from_cam, accepted_frames, rejected_frames


def save_trajectory_json(files, T_world_from_cam, accepted_frames, rejected_frames, out_path):
    data = {
        "frames": [],
        "accepted_frames": accepted_frames,
        "rejected_frames": rejected_frames,
    }

    for i, (f, T) in enumerate(zip(files, T_world_from_cam)):
        data["frames"].append({
            "idx": i,
            "file": f.name,
            "T_world_from_camera": T.tolist()
        })

    Path(out_path).write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )

    print(f"[SAVE] trajectory: {out_path}")


def visualize_cloud(pcd):
    coord = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.3,
        origin=[0, 0, 0]
    )

    o3d.visualization.draw_geometries(
        [pcd, coord],
        window_name="Offline ICP Fusion Result",
        width=1280,
        height=720
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=str,
        default=r"D:\CS231N\orbberc\pointcloud_frames",
        help="folder containing frame_000.ply, frame_001.ply, ..."
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default="frame_*.ply",
        help="point cloud filename pattern"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="global_cloud.ply",
        help="output fused point cloud path"
    )

    parser.add_argument(
        "--trajectory",
        type=str,
        default="trajectory_icp.json",
        help="output camera trajectory json"
    )

    parser.add_argument(
        "--voxel",
        type=float,
        default=0.02,
        help="voxel size for ICP preprocessing, meter"
    )

    parser.add_argument(
        "--final-voxel",
        type=float,
        default=0.01,
        help="voxel size for final global cloud, meter"
    )

    parser.add_argument(
        "--min-fitness",
        type=float,
        default=0.25,
        help="reject ICP if fitness below this"
    )

    parser.add_argument(
        "--max-rmse",
        type=float,
        default=0.08,
        help="reject ICP if rmse above this, meter"
    )

    parser.add_argument(
        "--target",
        choices=["previous", "global"],
        default="previous",
        help="ICP target: previous frame or accumulated global cloud"
    )

    parser.add_argument(
        "--no-vis",
        action="store_true",
        help="do not show Open3D visualization"
    )

    args = parser.parse_args()

    pcds_with_files = load_point_clouds(args.input, args.pattern)

    use_previous_as_target = args.target == "previous"

    global_pcd, trajectory, accepted, rejected = fuse_incremental_icp(
        pcds_with_files=pcds_with_files,
        voxel_size=args.voxel,
        final_voxel_size=args.final_voxel,
        min_fitness=args.min_fitness,
        max_rmse=args.max_rmse,
        use_previous_as_target=use_previous_as_target,
    )

    o3d.io.write_point_cloud(args.output, global_pcd)
    print(f"[SAVE] fused cloud: {args.output}")
    print(f"[INFO] final points: {np.asarray(global_pcd.points).shape[0]}")

    files = [x[0] for x in pcds_with_files]
    save_trajectory_json(
        files=files,
        T_world_from_cam=trajectory,
        accepted_frames=accepted,
        rejected_frames=rejected,
        out_path=args.trajectory
    )

    if not args.no_vis:
        visualize_cloud(global_pcd)


if __name__ == "__main__":
    main()

    # python
    # offline_icp_fusion.py ^
    # --input
    # D:\CS231N\orbberc\pointcloud_frames ^
    # --pattern
    # frame_ *.ply ^
    # --output
    # global_cloud.ply ^
    # --trajectory
    # trajectory_icp.json ^
    # --voxel
    # 0.02 ^
    # --final - voxel
    # 0.01

    