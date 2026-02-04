"""
weights.py
===================================================
将全班40分钟视频裁剪为单人6s视频。
主要功能：
1. 低频检测：降低计算成本，仅在特定间隔帧运行 YOLO。
2. 空间锚定 (Spatial Anchoring)：
   - 初始帧根据空间位置排序分配固定 ID。
   - 后续帧基于几何距离匹配更新坐标，严防 ID 丢失或增加。
3. 动态裁剪与尺寸归一化：保证输出视频流的稳定性。
===================================================
"""

import cv2
import os
import math
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm
import config  # 导入配置


class StudentTracker:
    """
    学生追踪器类
    负责维护单个学生的坐标状态，并将该区域画面写入独立视频文件
    """

    def __init__(self, id, box, video_info, save_root):
        self.id = id
        self.box = box  # 格式: [x1, y1, x2, y2]

        # 计算初始尺寸
        w = box[2] - box[0]
        h = box[3] - box[1]

        # 初始化视频写入器
        self.save_path = os.path.join(save_root, f"student_{id}.mp4")
        fps, fourcc, _, _ = video_info

        # 设定固定的画布尺寸 (基于初始检测尺寸稍微放大，作为基准)
        # 这是一个关键步骤：VideoWriter 要求每一帧尺寸必须严格一致
        self.canvas_w = int(w * 1.1)
        self.canvas_h = int(h * 1.1)

        # 确保尺寸非零且为偶数(某些编码器要求)
        self.canvas_w = max(2, self.canvas_w + (self.canvas_w % 2))
        self.canvas_h = max(2, self.canvas_h + (self.canvas_h % 2))

        self.writer = cv2.VideoWriter(
            self.save_path, fourcc, fps, (self.canvas_w, self.canvas_h)
        )

    def update_box(self, new_box):
        """更新坐标，但保持ID不变"""
        self.box = new_box

    def get_center(self):
        """获取当前框的中心点坐标"""
        return ((self.box[0] + self.box[2]) // 2, (self.box[1] + self.box[3]) // 2)

    def write_frame(self, full_frame):
        """根据当前box裁剪并写入"""
        x1, y1, x2, y2 = self.box
        h_img, w_img = full_frame.shape[:2]

        # 边界保护
        nx1 = max(0, x1)
        ny1 = max(0, y1)
        nx2 = min(w_img, x2)
        ny2 = min(h_img, y2)

        # 异常检查：如果坐标非法或宽/高为0
        if nx2 <= nx1 or ny2 <= ny1:
            # 写入黑色空帧以保持时长同步
            crop = np.zeros((self.canvas_h, self.canvas_w, 3), dtype=np.uint8)
        else:
            crop = full_frame[ny1:ny2, nx1:nx2]
            # 强制缩放到固定尺寸，防止崩溃
            crop = cv2.resize(crop, (self.canvas_w, self.canvas_h))

        self.writer.write(crop)

    def release(self):
        self.writer.release()


def expand_box(box, img_w, img_h):
    """根据配置文件中的比例扩充检测框"""
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

    nw = int(w * (1 + config.EXPAND_RATIO_W))
    nh = int(h * (1 + config.EXPAND_RATIO_H))

    nx1 = max(0, cx - nw // 2)
    ny1 = max(0, cy - nh // 2)
    nx2 = min(img_w, cx + nw // 2)
    ny2 = min(img_h, cy + nh // 2 + nh // 12)  # 底部重心通常偏下，多留一点空间

    return [int(nx1), int(ny1), int(nx2), int(ny2)]


def calculate_distance(pt1, pt2):
    """计算欧氏距离"""
    return math.sqrt((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2)


def sort_boxes_spatially(boxes):
    """
    对初始框进行空间排序，确保ID分配有序。
    逻辑：将画面分为若干行，行内按x坐标排序。
    """
    centers = []
    for box in boxes:
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        centers.append((cy, cx, box))

    # 模糊分行逻辑：假设每 80 像素高度为一行 (根据实际视频分辨率调整)
    # 通过 y // 80 来进行桶排序
    centers.sort(key=lambda k: (k[0] // 80, k[1]))

    return [c[2] for c in centers]


def process_video():
    """主处理逻辑：读取视频，执行追踪，生成独立学生视频"""

    # 1. 初始化
    print(f"正在加载模型: {config.YOLO_MODEL_PATH}")
    model = YOLO(config.YOLO_MODEL_PATH)

    cap = cv2.VideoCapture(config.VIDEO_PATH)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {config.VIDEO_PATH}")

    # 获取视频属性
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    video_info = (fps, fourcc, width, height)

    # 计算检测间隔 (帧数)
    adjust_interval_frames = int(fps * config.ADJUST_INTERVAL_SEC)

    students = []  # 存储所有 StudentTracker 对象

    print(f"开始处理视频。总帧数: {total_frames}。检测校准间隔: {adjust_interval_frames} 帧。")

    # 2. 逐帧循环
    for frame_idx in tqdm(range(total_frames), desc="Video Processing"):
        ret, frame = cap.read()
        if not ret:
            break

        # ====================
        # 策略A: 检测与校准 (只在关键帧运行)
        # ====================
        if frame_idx % adjust_interval_frames == 0:
            # 运行 YOLO 推理
            results = model(frame, conf=config.CONF_THRESHOLD, verbose=False)

            # 提取并扩充检测框
            raw_boxes = results[0].boxes.xyxy.cpu().numpy()
            expanded_boxes = [expand_box(b, width, height) for b in raw_boxes]

            # --- 分支1: 视频第一帧 (初始化 ID) ---
            if frame_idx == 0:
                # 排序并创建学生对象
                sorted_boxes = sort_boxes_spatially(expanded_boxes)

                os.makedirs(config.SAVE_PATH_ROOT, exist_ok=True)
                for i, box in enumerate(sorted_boxes):
                    tracker = StudentTracker(i, box, video_info, config.SAVE_PATH_ROOT)
                    students.append(tracker)

                print(f"\n[Init] 初始化完成。锁定学生数量: {len(students)}。ID分配完毕。")

            # --- 分支2: 后续校准帧 (更新位置) ---
            else:
                # 贪婪匹配：为每个已有的 ID 寻找最近的新检测框
                used_new_box_indices = set()

                for student in students:
                    old_center = student.get_center()
                    best_match_idx = -1
                    min_dist = float('inf')

                    # 在所有新框中寻找距离最近的
                    for i, new_box in enumerate(expanded_boxes):
                        if i in used_new_box_indices:
                            continue  # 这个新框已经被分配了

                        new_center = ((new_box[0] + new_box[2]) // 2, (new_box[1] + new_box[3]) // 2)
                        dist = calculate_distance(old_center, new_center)

                        if dist < min_dist:
                            min_dist = dist
                            best_match_idx = i

                    # 只有距离小于阈值才更新，否则保持原位 (抗遮挡/抗漏检)
                    if best_match_idx != -1 and min_dist < config.MATCH_DISTANCE_THR:
                        student.update_box(expanded_boxes[best_match_idx])
                        used_new_box_indices.add(best_match_idx)
                        # print(f"ID {student.id} 位置已校准。")
                    else:
                        # 没找到匹配，保持不动
                        pass

                        # ====================
        # 策略B: 裁剪与写入 (每一帧都运行)
        # ====================
        for student in students:
            student.write_frame(frame)

    # 3. 收尾工作
    cap.release()
    for s in students:
        s.release()

    print(f"\n处理结束。学生视频已保存至: {config.SAVE_PATH_ROOT}")
    return [s.id for s in students]


def split_video_file(input_path, output_dir):
    """辅助函数：对单个视频文件进行切片"""
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"无法打开视频进行切片: {input_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    frames_per_segment = int(fps * config.SEGMENT_DURATION)

    out = None
    frame_idx = 0
    seg_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret: break

        if frame_idx % frames_per_segment == 0:
            if out: out.release()
            seg_name = os.path.join(output_dir, f"segment_{seg_idx:04d}.mp4")
            out = cv2.VideoWriter(seg_name, fourcc, fps, (width, height))
            seg_idx += 1

        out.write(frame)
        frame_idx += 1

    if out: out.release()
    cap.release()
