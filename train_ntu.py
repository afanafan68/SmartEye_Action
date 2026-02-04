"""
文件名: train_ntu.py
功能: 
    加载处理好的 'ntu_classroom_subset.npz' 数据集，
    并在 TriStreamFusionModel (三流融合模型) 上进行训练和验证。
    
    这是一个基准测试 (Benchmark)，用于验证模型架构在公开标准数据集上的有效性。

依赖:
    - ntu_classroom_subset.npz (由 prepare_ntu_subset.py 生成)
    - tri_stream_fusion_model.py (你的核心模型文件)
    
流程:
    1. 加载数据 -> TensorDataset -> DataLoader
    2. 初始化模型 (Mode='ntu', Num_Classes=7)
    3. 训练循环 (Train Loop)
    4. 验证循环 (Validation Loop)
    5. 保存最佳权重
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import os

# 导入你的模型
# 请确保 tri_stream_fusion_model.py 在同一目录下
from tri_stream_fusion_model import TriStreamFusionModel

# === 超参数配置 ===
DATA_PATH = 'ntu_classroom_subset.npz'
BATCH_SIZE = 32 # 如果显存够大，可以改大到 64 或 128
LR = 0.001
EPOCHS = 50
NUM_CLASSES = 7  # 我们筛选了 7 个类别
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE_PATH = 'weights/best_ntu_model.pt'

def load_dataloaders(path, batch_size):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file {path} not found. Please run prepare_ntu_subset.py first.")
        
    print(f"Loading data from {path}...")
    data = np.load(path)
    
    x_train = torch.from_numpy(data['x_train']) # [N, 180, 25, 3]
    y_train = torch.from_numpy(data['y_train']) # [N]
    x_test = torch.from_numpy(data['x_test'])
    y_test = torch.from_numpy(data['y_test'])
    
    print(f"Train samples: {len(x_train)} | Test samples: {len(x_test)}")
    
    # 创建 DataLoader
    train_ds = TensorDataset(x_train, y_train)
    test_ds = TensorDataset(x_test, y_test)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader

def train():
    # 1. 准备数据
    train_loader, val_loader = load_dataloaders(DATA_PATH, BATCH_SIZE)
    
    # 2. 初始化模型
    print(f"Initializing TriStreamFusionModel on {DEVICE}...")
    # 注意: dataset='ntu' 是关键，这会告诉模型使用 Kinect 的 25点配置
    model = TriStreamFusionModel(num_classes=NUM_CLASSES, dataset='ntu').to(DEVICE)
    
    # 3. 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    # 学习率调度器: 每 15 个 epoch 衰减一次学习率
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    
    best_acc = 0.0
    
    # 确保权重保存目录存在
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    
    print("\n--- Start Training ---")
    for epoch in range(EPOCHS):
        # --- Training Phase ---
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs) # Forward
            loss = criterion(outputs, labels)
            loss.backward()         # Backward
            optimizer.step()        # Update
            
            train_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        epoch_loss = train_loss / total_train
        epoch_acc = 100 * correct_train / total_train
        
        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                
        val_loss_avg = val_loss / total_val
        val_acc = 100 * correct_val / total_val
        
        # --- Logging ---
        print(f"Epoch {epoch+1}/{EPOCHS}: "
              f"Train Acc={epoch_acc:.2f}% (Loss={epoch_loss:.4f}) | "
              f"Val Acc={val_acc:.2f}% (Loss={val_loss_avg:.4f})")
        
        # --- Save Best Model ---
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  -> Best Model Saved! ({best_acc:.2f}%)")
            
        # Update Scheduler
        scheduler.step()

    print(f"\nTraining Finished. Best Validation Accuracy: {best_acc:.2f}%")
    print(f"Model saved to: {SAVE_PATH}")

if __name__ == '__main__':
    train()
