import torch
import torch.nn as nn
import torch.nn.functional as F
import config

class SpatialVectorEncoder(nn.Module):
    """
    维度 2: Spatial Graph Vector Encoder (空间图向量编码器)
    
    该模块汲取了 ST-GCN 和 CBAM 的思想，不直接处理点坐标，而是处理
    “骨骼向量(Bone Vectors)”。它显式地建模了肢体的方向和长度信息，
    并通过注意力机制自动聚焦于当前行为最相关的肢体。
    
    核心步骤:
    1. Vectorization: 将 33 个骨骼点转换为关键的骨骼向量 (如 手肘->手腕)。
    2. Spatial Attention: 学习每根骨骼的重要性权重 (例如写字时关注右手)。
    3. Temporal Conv: 使用 1D 卷积捕捉向量的方向变化模式。
    
    Args:
        input_dim (int): 输入坐标维度 (3 for x,y,z)
        embed_dim (int): 输出特征维度
    """
    
    def __init__(self, input_dim=config.SVE_INPUT_DIM, embed_dim=config.SVE_EMBED_DIM):
        super(SpatialVectorEncoder, self).__init__()
        
        # 1. 定义上半身关键骨骼连接 (基于 MediaPipe Pose Indices)
        # 格式: (Start_Index, End_Index)
        # 包含: 脊柱, 锁骨, 大臂, 小臂, 颈部指向头部
        self.bone_pairs = config.SVE_BONE_PAIRS
        
        self.num_bones = len(self.bone_pairs)
        self.input_channels = self.num_bones * input_dim # 12根骨头 * 3维 = 36通道
        
        # 2. 空间注意力模块 (Spatial Attention - 简化版 SE Block)
        # 目的: 给每一根骨头打分。Shape: [Batch, Num_Bones]
        self.attention_fc = nn.Sequential(
            nn.Linear(self.input_channels, config.SVE_ATTENTION_HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(config.SVE_ATTENTION_HIDDEN_DIM, self.num_bones),
            nn.Sigmoid() # 输出 0~1 之间的权重
        )
        
        # 3. 时域卷积网络 (TCN / Conv1D Layers)
        # 捕捉向量随时间的局部变化 (例如: 手臂向量角度的快速切换)
        self.conv_layers = nn.Sequential(
            # Layer 1: 捕捉短时特征
            nn.Conv1d(in_channels=self.input_channels, out_channels=config.SVE_CONV1_OUT_CHANNELS, kernel_size=config.SVE_KERNEL_SIZE, padding=config.SVE_PADDING),
            nn.BatchNorm1d(config.SVE_CONV1_OUT_CHANNELS),
            nn.ReLU(),
            
            # Layer 2: 下采样
            nn.MaxPool1d(kernel_size=config.SVE_POOL_KERNEL_SIZE),
            
            # Layer 3: 捕捉更长时特征
            nn.Conv1d(in_channels=config.SVE_CONV1_OUT_CHANNELS, out_channels=config.SVE_CONV2_OUT_CHANNELS, kernel_size=config.SVE_KERNEL_SIZE, padding=config.SVE_PADDING),
            nn.BatchNorm1d(config.SVE_CONV2_OUT_CHANNELS),
            nn.ReLU(),
            
            # Global Average Pooling: 压缩时间维度 [B, C, T] -> [B, C, 1]
            nn.AdaptiveAvgPool1d(1)
        )
        
        # 4. 最终映射层
        self.final_fc = nn.Sequential(
            nn.Linear(config.SVE_CONV2_OUT_CHANNELS, embed_dim),
            nn.ReLU()
        )
        
        print(f"[SpatialVectorEncoder] Initialized. Tracking {self.num_bones} bones.")

    def compute_vectors(self, x):
        """
        Input: x [Batch, Frames, Nodes, 3]
        Output: vectors [Batch, Frames, Num_Bones * 3]
        """
        batch_size, frames, _, _ = x.shape
        vectors_list = []
        
        for (idx_start, idx_end) in self.bone_pairs:
            # 计算向量: End_Node - Start_Node
            # Shape: [Batch, Frames, 3]
            vec = x[:, :, idx_end, :] - x[:, :, idx_start, :]
            
            # 归一化 (可选): 仅保留方向信息，忽略肢体长度差异 (Normalize to Unit Vector)
            # vec = F.normalize(vec, p=2, dim=-1) 
            
            vectors_list.append(vec)
        
        # 拼接所有向量 -> [Batch, Frames, Num_Bones * 3]
        # 这一步把拓扑结构平铺到了特征通道里
        out = torch.cat(vectors_list, dim=-1)
        return out

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): [Batch, 180, 33, 3]
        Returns:
            embedding (torch.Tensor): [Batch, embed_dim]
        """
        # 1. 计算骨骼向量特征
        # x_vec shape: [Batch, Frames, 36]
        x_vec = self.compute_vectors(x)
        
        # 2. 计算空间注意力 (Spatial Attention)
        # 我们先对时间维度求平均，得到这个视频片段中人体的"平均姿态特征"用于计算Attention
        # global_pose shape: [Batch, 36]
        global_pose = torch.mean(x_vec, dim=1)
        
        # attention_weights shape: [Batch, 12] (12根骨头)
        attn_weights = self.attention_fc(global_pose)
        
        # 将权重扩展到 3维坐标并扩展时间维度，应用到 x_vec
        # [B, 12] -> [B, 1, 12, 1] -> expand to [B, T, 12, 3] -> reshape to [B, T, 36]
        B, T, _ = x_vec.shape
        attn_weights = attn_weights.unsqueeze(1).unsqueeze(-1) # [B, 1, 12, 1]
        attn_weights = attn_weights.expand(-1, T, -1, 3).reshape(B, T, -1) # [B, T, 36]
        
        # 加权: 重要的骨骼向量数值保持，不重要的被抑制
        x_weighted = x_vec * attn_weights
        
        # 3. 卷积网络特征提取
        # Conv1d 需要输入 [Batch, Channels, Time]
        x_in = x_weighted.permute(0, 2, 1) 
        
        conv_out = self.conv_layers(x_in) # [B, 128, 1]
        conv_out = conv_out.squeeze(-1)   # [B, 128]
        
        # 4. 最终映射
        embedding = self.final_fc(conv_out)
        
        return embedding

# --- 测试代码 ---
if __name__ == "__main__":
    model = SpatialVectorEncoder(embed_dim=config.SVE_EMBED_DIM)
    dummy_input = torch.randn(8, 180, 33, 3)
    output = model(dummy_input)
    print("\n--- SpatialVectorEncoder Test ---")
    print(f"Input: {dummy_input.shape}")
    print(f"Output: {output.shape}")
    print("Test Successful.")
