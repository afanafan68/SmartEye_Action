import os
import torch
import torch.nn as nn
import numpy as np
import csv
from tqdm import tqdm
import config
from tri_stream_fusion_model import TriStreamFusionModel

# 定义动作类别 (按字母顺序排列，与训练时保持一致)
CLASS_NAMES = sorted(['listening', 'lookingar', 'playing', 'speaking', 'writing'])
# 0: listening, 1: lookingar, 2: playing, 3: speaking, 4: writing

def load_model(weights_path):
    """加载训练好的 TriStreamFusionModel"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on {device}...")
    
    # 初始化模型 (num_classes=5)
    # Explicitly use a dataset name other than 'ntu' to use the MediaPipe configuration in config.py
    # and avoid the bug in the 'ntu' branch of the model definition.
    model = TriStreamFusionModel(num_classes=len(CLASS_NAMES), dataset='action5')
    
    # 加载权重
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weight file not found: {weights_path}")
        
    checkpoint = torch.load(weights_path, map_location=device)
    # 处理可能存在的 state_dict 键前缀问题 (e.g. module.)
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
        
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, device

def get_student_features(student_dir):
    """读取指定学生的所有特征文件并排序"""
    files = [f for f in os.listdir(student_dir) if f.endswith('.npy')]
    # 假设文件名格式为 segment_xxxx.npy，按数字排序
    files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
    
    features = []
    for f in files:
        path = os.path.join(student_dir, f)
        data = np.load(path) # Shape: (Frames, 25, 4)
        
        # 预处理: 取前3通道 (x, y, z), 忽略可见度
        # 此时数据形状应为 (180, 25, 3)
        if data.shape[0] != 180:
             # 简单的处理: 截断或填充
            target_frames = 180
            curr_frames = data.shape[0]
            if curr_frames > target_frames:
                data = data[:target_frames]
            else:
                padding = np.zeros((target_frames - curr_frames, data.shape[1], data.shape[2]), dtype=data.dtype)
                data = np.concatenate((data, padding), axis=0)
                
        features.append(data[:, :, :3])
        
    return np.array(features) # (N_segments, 180, 25, 3)

def run_inference_analysis():
    # Setup simple file logging
    log_file = open("inference_log.txt", "w")
    def log(msg):
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    log("=========================================")
    log("   Part 3: 动作识别推理与融合分析")
    log("=========================================")
    
    # 1. 准备路径
    weights_path = os.path.join(config.BASE_DIR, "weights", "best_action_fusion.pt")
    feature_root = config.FEATURE_OUTPUT_DIR
    output_csv = os.path.join(config.BASE_DIR, "class_action.csv")
    
    # 2. 加载模型
    try:
        model, device = load_model(weights_path)
    except FileNotFoundError as e:
        log(str(e))
        return
    except Exception as e:
        log(f"Error loading model: {e}")
        return

    # 3. 初始化统计矩阵
    # 我们要统计每分钟(10个片段)内，各动作的人数
    # 假设我们只分析前10分钟 (100个片段)
    MINUTES_TO_ANALYZE = 10
    SEGMENTS_PER_MINUTE = 10
    TOTAL_SEGMENTS = MINUTES_TO_ANALYZE * SEGMENTS_PER_MINUTE
    
    # counts_per_minute[minute_idx][class_idx] = number_of_students
    counts_per_minute = np.zeros((MINUTES_TO_ANALYZE, len(CLASS_NAMES)), dtype=int)
    
    # 4. 遍历学生
    student_dirs = [d for d in os.listdir(feature_root) if os.path.isdir(os.path.join(feature_root, d)) and d.startswith("student_")]
    # 按 student_ID 数字排序
    try:
        student_dirs.sort(key=lambda x: int(x.split('_')[1]))
    except:
        pass # 如果命名不规范，就不强求排序
    
    log(f"Found {len(student_dirs)} students. Starting inference...")
    
    valid_students_count = 0
    
    with torch.no_grad():
        for student_folder in tqdm(student_dirs, desc="Analyzing Students"):
            student_path = os.path.join(feature_root, student_folder)
            
            # 读取特征
            # Shape: (Num_Segments, 180, 25, 3)
            features_np = get_student_features(student_path)
            
            num_segs = features_np.shape[0]
            if num_segs == 0: continue

            # 转换为 Tensor
            inputs = torch.from_numpy(features_np).float().to(device)
            
            # 推理
            # outputs: [Num_Segments, 5]
            logits = model(inputs)
            probs = torch.softmax(logits, dim=1) # 得到概率分布
            
            # --- 融合算法 (Fusion) ---
            # 目标：每 10 个片段融合为一个结果
            
            # 我们只取前 100 个片段 (10分钟)
            # 或者处理所有的，如果有更多
            limit = num_segs
            # 向下取整到 10 的倍数
            limit = (limit // SEGMENTS_PER_MINUTE) * SEGMENTS_PER_MINUTE
            
            if limit == 0:
                continue
                
            probs_trimmed = probs[:limit] # [limit, 5]
            
            # Reshape: [Minutes, 10, 5]
            num_minutes = limit // SEGMENTS_PER_MINUTE
            probs_reshaped = probs_trimmed.view(num_minutes, SEGMENTS_PER_MINUTE, -1)
            
            # Sum probabilites over the 10 segments (Confidence-based Voting)
            # [Minutes, 5]
            minute_scores = torch.sum(probs_reshaped, dim=1)
            
            # Decision: Argmax
            # [Minutes]
            final_actions = torch.argmax(minute_scores, dim=1).cpu().numpy()
            
            # --- 统计 ---
            for min_idx, action_idx in enumerate(final_actions):
                if min_idx < MINUTES_TO_ANALYZE:
                    counts_per_minute[min_idx][action_idx] += 1
            
            valid_students_count += 1

    # 5. 输出 CSV
    log(f"\nAnalysis complete for {valid_students_count} students.")
    log(f"Writing results to {output_csv}...")
    
    header = ['Time'] + CLASS_NAMES
    
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        
        for min_idx in range(MINUTES_TO_ANALYZE):
            # Time 从 1 开始
            row = [min_idx + 1] + counts_per_minute[min_idx].tolist()
            writer.writerow(row)
            
    log("Done.")
    log_file.close()

if __name__ == "__main__":
    run_inference_analysis()
