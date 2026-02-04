import torch
import torch.nn as nn
import config

class TemporalEvolutionEncoder(nn.Module):
    """
    维度 3: Standard BiLSTM Encoder (标准 BiLSTM 编码器)
    
    这是回归最纯粹设计的版本。不包含残差连接、LayerNorm 或 Self-Attention。
    
    工作流程:
    1. 骨盆归一化 (数据对齐)
    2. 展平特征
    3. BiLSTM 提取时序特征
    4. 时序聚合 (Global Average Pooling)
    5. 线性映射输出
    
    Args:
        input_nodes (int): 骨骼点数量 (33)
        input_coords (int): 坐标维度 (3)
        hidden_size (int): LSTM 隐藏层维度
        num_layers (int): LSTM 堆叠层数
        embed_dim (int): 输出特征维度
    """
    
    def __init__(self, input_nodes=config.TEE_INPUT_NODES, input_coords=config.TEE_INPUT_COORDS, hidden_size=config.TEE_HIDDEN_SIZE, num_layers=config.TEE_NUM_LAYERS, embed_dim=config.TEE_EMBED_DIM):
        super(TemporalEvolutionEncoder, self).__init__()
        
        self.input_features = input_nodes * input_coords
        
        # 1. 标准 BiLSTM 层
        # batch_first=True: 输入格式为 [Batch, Seq, Feature]
        # bidirectional=True: 输出维度翻倍 (hidden_size * 2)
        self.lstm = nn.LSTM(
            input_size=self.input_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=config.TEE_DROPOUT if num_layers > 1 else 0 # 仅在多层时使用 Dropout
        )
        
        # 2. 最终全连接层
        # 将 LSTM 的输出 (Hidden*2) 映射到目标维度
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, embed_dim),
            nn.ReLU()
        )
        
        print(f"[TemporalEvolutionEncoder] Initialized. Standard BiLSTM, Hidden: {hidden_size}")

    def normalize_to_hips(self, x):
        """
        骨盆中心归一化: 消除人体在画面中绝对位置的影响，仅保留相对姿态。
        """
        # x shape: [Batch, Frames, 33, 3]
        left_hip = x[:, :, 23:24, :]
        right_hip = x[:, :, 24:25, :]
        hip_center = (left_hip + right_hip) / 2.0
        return x - hip_center

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): [Batch, 180, 33, 3]
        Returns:
            embedding (torch.Tensor): [Batch, embed_dim]
        """
        batch_size, frames, nodes, coords = x.shape
        
        # 1. 预处理: 归一化
        x = self.normalize_to_hips(x)
        
        # 2. 展平: [B, 180, 33, 3] -> [B, 180, 99]
        x_flat = x.view(batch_size, frames, -1)
        
        # 3. BiLSTM 前向传播
        # self.lstm 返回: (output, (h_n, c_n))
        # output shape: [Batch, Frames, Hidden_Size * 2]
        lstm_out, _ = self.lstm(x_flat)
        
        # 4. 时序聚合 (Global Average Pooling)
        # 将 180 帧的特征取平均值，得到代表整段视频的特征向量
        # 相比只取最后一帧，取平均值对长序列更稳健
        # Shape: [Batch, 180, Hidden*2] -> [Batch, Hidden*2]
        global_feature = torch.mean(lstm_out, dim=1)
        
        # 5. 映射到输出空间
        embedding = self.fc(global_feature)
        
        return embedding

# --- 测试代码 ---
if __name__ == "__main__":
    model = TemporalEvolutionEncoder(hidden_size=config.TEE_HIDDEN_SIZE, embed_dim=config.TEE_EMBED_DIM)
    dummy_input = torch.randn(8, 180, 33, 3) # Batch=8, 180帧, 33点, xyz
    output = model(dummy_input)
    
    print("\n--- Standard BiLSTM Test ---")
    print(f"Input Shape: {dummy_input.shape}")
    print(f"Output Shape: {output.shape}") # 应为 [8, 64]
    print("Test Successful.")
