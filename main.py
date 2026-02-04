'''
main.py
================================
整个分解与动作识别的总控制文件 运行main.py可直接得到结果
================================
'''
import os
import yolo
import config
from concurrent.futures import ProcessPoolExecutor
import MP
from tqdm import tqdm
import get_minute_res

def main():
    # ===================================
    # Part1
    # print("=========================================")
    # print("   课堂多人视频追踪与切片系统启动")
    #
    # # 1. 执行核心追踪任务
    # # 返回所有检测到的学生 ID 列表
    # student_ids = yolo.process_video()
    #
    # # 2. 执行切片任务
    # print(f"\n开始对 {len(student_ids)} 个学生视频进行切片 (每 {config.SEGMENT_DURATION} 秒)...")
    #
    # for sid in student_ids:
    #     # 输入：刚才生成的学生独立视频
    #     input_video = os.path.join(config.SAVE_PATH_ROOT, f"student_{sid}.mp4")
    #
    #     # 输出：该学生的切片目录
    #     output_dir = os.path.join(config.SEGMENT_OUTPUT_DIR, f"student_{sid}")
    #
    #     print(f"正在处理 ID {sid}: {input_video} -> {output_dir}")
    #     yolo.split_video_file(input_video, output_dir)
    #
    # print("\n=========================================")
    # print("所有任务已完成！")
    # print(f"切片数据保存在: {config.SEGMENT_OUTPUT_DIR}")
    # print("=========================================")
    # ===================================
    # Part2
    # print("=========================================")
    # print("   多进程骨架提取启动")
    # print(f"   模型复杂度: {config.MP_MODEL_COMPLEXITY}")
    # print("=========================================")
    # input_root = config.SEGMENT_OUTPUT_DIR
    # if not os.path.exists(input_root):
    #     print(f"错误：找不到输入目录 {input_root}")
    #     return
    # # 1. 扫描任务
    # video_tasks = []
    # for root, dirs, files in os.walk(input_root):
    #     for file in files:
    #         if file.endswith(".mp4"):
    #             full_path = os.path.join(root, file)
    #             # 断点续传检查
    #             relative_path = os.path.relpath(full_path, config.SEGMENT_OUTPUT_DIR)
    #             save_path_npy = os.path.join(config.FEATURE_OUTPUT_DIR, relative_path).replace(".mp4", ".npy")

    #             if not os.path.exists(save_path_npy):
    #                 video_tasks.append(full_path)
    # total_files = len(video_tasks)
    # print(f"共发现 {total_files} 个待处理任务。")

    # if total_files == 0:
    #     return
    # # 2. 配置并发数
    # # 检测到的系统核心数: 16 (逻辑核) / 12 (物理核)
    # # 建议只使用逻辑核数的 75% 左右，防止内存溢出或系统卡死
    # # 对于您的 16GB 内存，建议设置在 8-12 之间。
    # import multiprocessing
    # cpu_count = multiprocessing.cpu_count()
    # # 自动设置为核心数 - 4 (保留资源给系统)，最大不超过 12 (防爆内存)
    # MAX_WORKERS = min(cpu_count - 4, 12)

    # print(f"启动 {MAX_WORKERS} 个并行进程...")
    # # 3. 开始并行处理
    # with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
    #     # 使用 tqdm 监控进度
    #     # executor.map 会按顺序分发任务
    #     results = list(tqdm(
    #         executor.map(MP.process_single_video_safe, video_tasks),
    #         total=total_files,
    #         unit="video"
    #     ))
    # # 统计成功率
    # success_count = sum(results)
    # print("\n=========================================")
    # print(f"处理完成！成功: {success_count}/{total_files}")
    # print(f"数据保存至: {config.FEATURE_OUTPUT_DIR}")
    # print("=========================================")
    # Part3
    get_minute_res.run_inference_analysis()

if __name__ == "__main__":
    main()
