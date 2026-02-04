"""
文件名: prepare_ntu_subset.py
功能: 
    从 NTU60_CS.npz 原始大数据集中，筛选出特定的 7 类动作，
    并进行帧数归一化(180帧)，保存为轻量级的 ntu_classroom_subset.npz。
    
筛选类别 (NTU ID -> 本地 ID):
    A8:  Sitting down (坐下)        -> Class 0
    A10: Clapping (鼓掌)            -> Class 1
    A11: Reading (读书)             -> Class 2
    A12: Writing (写字)             -> Class 3
    A29: Playing with phone (玩手机) -> Class 4
    A34: Rub hands (搓手)           -> Class 5
    A36: Shake head (摇头/左顾右盼)  -> Class 6

依赖: numpy, scipy
用法: 请确保 'NTU60_CS.npz' 在当前目录下，直接运行此脚本。
"""

import numpy as np
import os
from scipy import signal

# === 配置区域 ===
INPUT_FILE = 'NTU60_CS.npz'
OUTPUT_FILE = 'ntu_classroom_subset.npz'
TARGET_FRAMES = 180

# NTU 原始 ID (1-based) 到 本地 ID (0-based) 的映射
# 注意：NTU60_CS.npz 里的 y_train 通常是 0-59 (即原始ID - 1)
# 所以这里我们在映射时，键值使用 (原始ID - 1)
TARGET_MAPPING = {
    7:  0,  # A8  Sitting down (ID-1 = 7)
    9:  1,  # A10 Clapping
    10: 2,  # A11 Reading
    11: 3,  # A12 Writing
    28: 4,  # A29 Playing with phone
    33: 5,  # A34 Rub two hands
    35: 6   # A36 Shake head
}

def resample_data(data, target_frames=180):
    """
    将视频数据重采样到固定的帧数。
    Input: [C, T, V, M] (通道3, 帧数T, 节点25, 人数2)
           OR [T, Features] (帧数T, 特征150)
    Output: [target_frames, V, C] (只保留第一个人)
    """
    
    if data.ndim == 4:
        # 格式: [C, T, V, M]
        C, T, V, M = data.shape
        # 1. 只取第一个人 (M=0)
        person_data = data[:, :, :, 0] # [C, T, V]
        # 2. 转置为 [T, V, C]
        person_data = person_data.transpose(1, 2, 0)
        flat_data = person_data.reshape(T, -1)
        V_out = V
        C_out = C
        
    elif data.ndim == 2:
        # 格式: [T, Features] (Observed: 300, 150)
        T, F = data.shape
        # 假设 Features = M * V * C = 2 * 25 * 3 = 150
        # 取第一个人 (前75维)
        if F == 150:
            flat_data = data[:, :75] # [T, 75]
            V_out = 25
            C_out = 3
        else:
            # 尝试自适应
            flat_data = data
            V_out = 25
            C_out = F // V_out
    else:
        raise ValueError(f"Unknown data shape: {data.shape}")

    # Scipy resample (傅里叶方法)
    resampled_flat = signal.resample(flat_data, target_frames)
    
    # 恢复形状 [Target_Frames, V, C]
    resampled_data = resampled_flat.reshape(target_frames, V_out, C_out)
    
    return resampled_data

def process_dataset():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return

    print(f"--- Loading {INPUT_FILE} ---")
    # mmap_mode='r' 允许只读模式访问大文件，不占用巨量内存
    data = np.load(INPUT_FILE, mmap_mode='r')
    
    # 获取原始数据句柄
    x_train_raw = data['x_train'] # (N, 3, 300, 25, 2)
    y_train_raw = data['y_train'] # (N, 1)
    x_test_raw = data['x_test']
    y_test_raw = data['y_test']
    
    print(f"Raw Train Shape: {x_train_raw.shape}")
    print(f"Raw Test Shape:  {x_test_raw.shape}")

    # --- 内部函数：处理单个子集 ---
    def filter_and_process(x_raw, y_raw, name="Train"):
        print(f"\nProcessing {name} set...")
        x_list = []
        y_list = []
        
        # 处理标签：如果是 One-Hot 编码 (N, 60)，转换为索引 (N,)
        if y_raw.ndim == 2 and y_raw.shape[1] > 1:
            print(f"  Detected One-Hot labels with shape {y_raw.shape}, converting to indices...")
            y_indices = np.argmax(y_raw, axis=1)
        else:
            y_indices = y_raw.flatten()

        target_keys = list(TARGET_MAPPING.keys())
        
        # 掩码筛选
        mask = np.isin(y_indices, target_keys)
        indices = np.where(mask)[0]
        total = len(indices)
        
        print(f"Found {total} samples matching target classes.")
        
        for i, idx in enumerate(indices):
            # 进度打印
            if (i+1) % 500 == 0:
                print(f"  Processed {i+1}/{total}")
                
            # 1. 获取原始数据 (复制到内存)
            # 格式: [C, T, V, M] -> [3, 300, 25, 2]
            sample = np.array(x_raw[idx])
            original_label = y_indices[idx]
            
            # 2. 重采样和格式转换
            # -> [180, 25, 3]
            processed_sample = resample_data(sample, TARGET_FRAMES)
            
            # 3. 映射标签
            new_label = TARGET_MAPPING[original_label]
            
            x_list.append(processed_sample)
            y_list.append(new_label)
            
        return np.array(x_list, dtype=np.float32), np.array(y_list, dtype=np.int64)

    # 执行处理
    x_train, y_train = filter_and_process(x_train_raw, y_train_raw, "Train")
    x_test, y_test = filter_and_process(x_test_raw, y_test_raw, "Test")
    
    print(f"\n--- Processing Complete ---")
    print(f"Final Train: {x_train.shape}, Labels: {y_train.shape}")
    print(f"Final Test:  {x_test.shape}, Labels: {y_test.shape}")
    
    # 保存
    np.savez(OUTPUT_FILE, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    print(f"Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    process_dataset()
