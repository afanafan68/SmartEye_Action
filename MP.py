"""
MP.py (上半身优化版)
===================================================
用 MediaPipe 提取视频切片中的人体骨架特征。仅保留上半身关键点 (Index 0-24)，去除下半身噪声。

输入：output/student_clips_6s 下的 .mp4 视频
输出：output/features 下的 .npy 数据文件
      数据形状: (帧数, 25, 4) -> 25个关键点, [x, y, z, vis]
===================================================
"""
import cv2
import os
import numpy as np
import config
import gc
import mediapipe as mp
import mediapipe as mp
try:
    mp_pose = mp.solutions.pose
except AttributeError:
    # Fallback for some environments
    import mediapipe.python.solutions.pose as mp_pose
print(f"DEBUG: MediaPipe Pose 模块加载成功: {mp_pose}")


def process_single_video_safe(args):
    """
    单个视频处理函数。
    支持两种参数格式：
    1. video_path (str): 用于 main.py 推理，自动计算保存路径 (output/features/...)
    2. (video_path, save_path) (tuple): 用于 train_main.py 训练，指定保存路径
    """
    video_path = None
    save_path = None

    if isinstance(args, str):
        video_path = args
    elif isinstance(args, (tuple, list)) and len(args) == 2:
        video_path, save_path = args
    else:
        print(f"Error: Invalid arguments for process_single_video_safe: {args}")
        return False

    # 1. 初始化 Pose 实例
    try:
        # 注意：这里直接使用 mp_pose.Pose，而不是 mp.solutions.pose.Pose
        pose_tracker = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=config.MP_MODEL_COMPLEXITY,
            smooth_landmarks=True,
            min_detection_confidence=config.MP_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MP_MIN_TRACKING_CONFIDENCE
        )
    except Exception as e:
        print(f"MediaPipe 初始化崩溃: {e}")
        return False
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        # 如果初始化失败，尝试关闭 tracker
        if 'pose_tracker' in locals(): pose_tracker.close()
        return False

    frames_data = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose_tracker.process(frame_rgb)
            frame_landmarks = []
            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                for idx in config.UPPER_BODY_INDICES:
                    lm = landmarks[idx]
                    frame_landmarks.append([lm.x, lm.y, lm.z, lm.visibility])
            else:
                frame_landmarks = [[0.0, 0.0, 0.0, 0.0]] * len(config.UPPER_BODY_INDICES)
            frames_data.append(frame_landmarks)
    except Exception as e:
        print(f"处理错误 {video_path}: {e}")
        return False
    finally:
        cap.release()
        if 'pose_tracker' in locals():
            pose_tracker.close()
    if len(frames_data) > 0:
        try:
            # Determine save path
            save_path_npy = save_path
            if save_path_npy is None:
                # Default logic for inference
                relative_path = os.path.relpath(video_path, config.SEGMENT_OUTPUT_DIR)
                save_path_npy = os.path.join(config.FEATURE_OUTPUT_DIR, relative_path).replace(".mp4", ".npy")
            
            os.makedirs(os.path.dirname(save_path_npy), exist_ok=True)

            np_data = np.array(frames_data, dtype=np.float32)
            np.save(save_path_npy, np_data)

            del np_data
            del frames_data
            gc.collect()
            return True
        except Exception as e:
            print(f"保存错误: {e}")
            return False
    return False
