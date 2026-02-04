import torch
import torch.nn as nn
import config

class KineticStatEncoder(nn.Module):
    """
    维度 1: Kinetic Statistic Encoder (运动统计编码器)
    
    该模块实现了基于人体骨骼点分组的运动能量特征提取。
    它通过计算不同时间间隔（Step）下的骨骼点欧几里得位移，并统计其
    均值（Mean）和方差（Variance），来捕捉人体的动/静特征。
    
    分组策略 (基于 MediaPipe Pose):
    - Head (头部): Indices 0~10
    - Torso (躯干+手臂上段): Indices 11~16, 23, 24
    - Hand_L (左手手指): Indices 17, 19, 21
    - Hand_R (右手手指): Indices 18, 20, 22
    
    Args:
        input_dim (int): 输入的每个骨骼点的坐标维度 (通常为 2 或 3)
        embed_dim (int): MLP 输出的特征向量维度 (用于后续融合)
    """
    
    def __init__(self, input_dim=config.KSE_INPUT_DIM, embed_dim=config.KSE_EMBED_DIM):
        super(KineticStatEncoder, self).__init__()
        
        # 1. 定义骨骼点分组 (MediaPipe Indices)
        # 使用 register_buffer 确保这些常量在模型保存/加载和设备移动(CPU/GPU)时自动处理
        self.register_buffer('idx_head', torch.tensor(config.KSE_IDX_HEAD, dtype=torch.long))
        self.register_buffer('idx_torso', torch.tensor(config.KSE_IDX_TORSO, dtype=torch.long))
        self.register_buffer('idx_hand_l', torch.tensor(config.KSE_IDX_HAND_L, dtype=torch.long))
        self.register_buffer('idx_hand_r', torch.tensor(config.KSE_IDX_HAND_R, dtype=torch.long))
        
        self.groups = config.KSE_GROUPS
        
        # 2. 定义时间间隔 (d1, d2)
        self.steps = config.KSE_STEPS
        
        # 3. 计算 MLP 的输入维度
        # Input Size = 组数(4) * 间隔数(2) * 统计量数(2: Mean+Var)
        self.stats_dim = len(self.groups) * len(self.steps) * 2 
        
        # 4. 定义 MLP (多层感知机)
        # 结构: Linear -> BatchNorm -> ReLU -> Linear
        self.mlp = nn.Sequential(
            nn.Linear(self.stats_dim, config.KSE_HIDDEN_DIM),
            nn.BatchNorm1d(config.KSE_HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(config.KSE_DROPOUT), # 防止过拟合
            nn.Linear(config.KSE_HIDDEN_DIM, embed_dim),
            nn.ReLU() # 输出特征通常通过 ReLU 激活，保证非负性 (可选)
        )
        
        print(f"[KineticStatEncoder] Initialized. Expecting input stats dimension: {self.stats_dim}")

    def get_group_indices(self, group_name):
        if group_name == 'head': return self.idx_head
        if group_name == 'torso': return self.idx_torso
        if group_name == 'hand_l': return self.idx_hand_l
        if group_name == 'hand_r': return self.idx_hand_r
        return None

    def compute_distances(self, x, step):
        """
        计算时间间隔为 step 的欧几里得距离
        Input: x [Batch, Frames, Nodes, Coords]
        Output: dists [Batch, Frames-step, Nodes]
        """
        # 错位想减: P(t+step) - P(t)
        diff = x[:, step:, :, :] - x[:, :-step, :, :]
        # 计算欧几里得范数 (L2 Norm)
        dists = torch.norm(diff, dim=-1) 
        return dists

    def forward(self, x):
        """
        前向传播
        
        Args:
            x (torch.Tensor): 原始骨骼数据 
                              Shape: [Batch_Size, Frames, Num_Nodes, Coords]
                              例如: [32, 180, 33, 3]
        
        Returns:
            features (torch.Tensor): 编码后的运动特征向量
                                     Shape: [Batch_Size, embed_dim]
        """
        batch_size = x.shape[0]
        stats_list = []

        # --- 特征提取阶段 (无需学习参数，纯数学计算) ---
        for step in self.steps:
            # 1. 计算该步长下的所有点位移 [B, T', V]
            full_dists = self.compute_distances(x, step)
            
            for group_name in self.groups:
                # 2. 提取特定组的索引
                indices = self.get_group_indices(group_name)
                
                # 3. 获取该组的距离数据 [B, T', V_group]
                group_dists = torch.index_select(full_dists, 2, indices)
                
                # 4. 空间聚合: 先对该组内的所有点取平均，代表该部位在某一帧的整体移动量
                # Shape: [B, T', V_group] -> [B, T']
                part_movement_over_time = torch.mean(group_dists, dim=2)
                
                # 5. 时间聚合: 统计该部位在整个视频片段中的 均值 和 方差
                # Shape: [B]
                mean_val = torch.mean(part_movement_over_time, dim=1)
                var_val = torch.var(part_movement_over_time, dim=1) # 也可以用 std
                
                stats_list.append(mean_val)
                stats_list.append(var_val)

        # --- 拼接特征 ---
        # Stack 所有的统计标量 -> [Batch, Num_Stats]
        # Num_Stats = 4 groups * 2 steps * 2 metrics = 16
        x_stats = torch.stack(stats_list, dim=1)
        
        # --- MLP 编码阶段 ---
        embedding = self.mlp(x_stats)
        
        return embedding

# --- 用于测试的主程序块 ---
if __name__ == "__main__":
    # 模拟参数
    BATCH_SIZE = 8
    FRAMES = 180
    NUM_NODES = 33 # MediaPipe 标准
    
    # 1. 实例化模型
    model = KineticStatEncoder(input_dim=config.KSE_INPUT_DIM, embed_dim=config.KSE_EMBED_DIM)
    
    # 2. 创建模拟数据 (随机噪声模拟骨骼点)
    # 实际使用时，请确保数据已经过预处理（如归一化，以Hip为原点等）
    dummy_input = torch.randn(BATCH_SIZE, FRAMES, NUM_NODES, config.KSE_INPUT_DIM)
    
    # 3. 前向传播
    output = model(dummy_input)
    
    print("\n--- Model Test Output ---")
    print(f"Input Shape: {dummy_input.shape}")
    print(f"Output Shape: {output.shape}") # 应该是 [8, 32]
    print("Test Successful.")
