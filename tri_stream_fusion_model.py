import torch
import torch.nn as nn
import config

# 假设你已经将之前的代码保存为相应的文件
# 如果在一个大文件中，可以直接调用类名
from kinetic_stat_encoder import KineticStatEncoder        # 分支 1
from spatial_vector_encoder import SpatialVectorEncoder    # 分支 2
from temporal_evolution_encoder import TemporalEvolutionEncoder # 分支 3

class SEFusionBlock(nn.Module):
    """
    SE-Fusion (Squeeze-and-Excitation Fusion) 模块
    
    功能: 动态地学习不同特征通道的重要性。
    逻辑:
    1. Squeeze: 将高维特征压缩到瓶颈层，感知全局信息。
    2. Excitation: 生成每个通道的权重 (0~1)。
    3. Scale: 对原始特征进行加权重标定。
    """
    def __init__(self, channel, reduction=config.SE_REDUCTION):
        super(SEFusionBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1) # 如果输入是时序才需要，这里输入是向量，其实不需要
        
        self.fc = nn.Sequential(
            # Squeeze: 降维 (e.g., 160 -> 20)
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            
            # Excitation: 升维 (20 -> 160)
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid() # 输出权重 0~1
        )

    def forward(self, x):
        # x shape: [Batch, Channel]
        b, c = x.size()
        
        # 生成权重
        y = self.fc(x) # [Batch, Channel]
        
        # 重标定: 原始特征 * 权重
        return x * y

class TriStreamFusionModel(nn.Module):
    """
    三维特征融合动作识别模型
    
    集成了三个维度的特征提取器，并使用 SE-Fusion 进行自适应融合。
    
    Args:
        num_classes (int): 分类类别数 (默认 5: 听课, 左顾右盼, 玩东西, 说话, 写字)
        dropout (float): 全连接层的 Dropout 比率
    """
    def __init__(self, num_classes=config.NUM_CLASSES, dropout=config.TSF_DROPOUT, dataset='ntu'):
        super(TriStreamFusionModel, self).__init__()
        if dataset == 'ntu':
            # 使用 Kinect 配置
            cfg = config.KINECT_CONFIG # 上面定义的字典
            
            # --- 实例化分支 ---
            # 你需要修改子模块代码，允许传入 indices 和 bone_pairs
            # 或者，简单粗暴点，我们假设子模块已经修改好了，或者我们在这里动态修改它们的属性
            
            self.dim1_kinetic = KineticStatEncoder(input_dim=3, embed_dim=32)
            # 动态覆盖索引
            self.dim1_kinetic.idx_head = torch.tensor(cfg['indices']['head'], dtype=torch.long)
            self.dim1_kinetic.idx_torso = torch.tensor(cfg['indices']['torso'], dtype=torch.long)
            self.dim1_kinetic.idx_hand_l = torch.tensor(cfg['indices']['hand_l'], dtype=torch.long)
            self.dim1_kinetic.idx_hand_r = torch.tensor(cfg['indices']['hand_r'], dtype=torch.long)
            
            self.dim2_spatial = SpatialVectorEncoder(input_dim=3, embed_dim=64)
            # 动态覆盖骨骼对
            self.dim2_spatial.bone_pairs = cfg['bone_pairs']
            self.dim2_spatial.num_bones = len(cfg['bone_pairs'])
            # 重新初始化一下这层的投影层，因为骨头数量变了 (12 -> 12, 好像刚好没变，运气不错)
            # 如果数量变了，需要 self.dim2_spatial.attention_fc = ...
            
            self.dim3_temporal = TemporalEvolutionEncoder(
                input_nodes=25, # 变成 25
                input_coords=3, 
                hidden_size=128, 
                embed_dim=64
            )
            # 覆盖归一化用的 Hip 索引
            # 你需要在 TemporalEncoder 里把 23,24 改成 cfg['hip_indices']
            
            # --- 补充 NTU 模式下的融合层和分类器 ---
            self.fusion_dim = 32 + 64 + 64  # 对应上面的 embed_dim
            self.fusion_layer = SEFusionBlock(channel=self.fusion_dim, reduction=config.SE_REDUCTION)
            
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(self.fusion_dim, 64),
                nn.ReLU(),
                nn.Linear(64, num_classes)
            )
            
        else:
            # --- 1. 实例化三个维度的编码器 ---
            
            # 维度 1: 运动统计 (Kinetic Stat) -> Output: 32维
            self.dim1_kinetic = KineticStatEncoder(input_dim=config.KSE_INPUT_DIM, embed_dim=config.KSE_EMBED_DIM)
            
            # 维度 2: 空间向量 (Spatial Vector) -> Output: 64维
            self.dim2_spatial = SpatialVectorEncoder(input_dim=config.SVE_INPUT_DIM, embed_dim=config.SVE_EMBED_DIM)
            
            # 维度 3: 时序演变 (Temporal Evolution) -> Output: 64维
            self.dim3_temporal = TemporalEvolutionEncoder(
                input_nodes=config.TEE_INPUT_NODES, 
                input_coords=config.TEE_INPUT_COORDS, 
                hidden_size=config.TEE_HIDDEN_SIZE, 
                embed_dim=config.TEE_EMBED_DIM
            )
            
            # 计算融合后的总维度: 32 + 64 + 64 = 160
            self.fusion_dim = config.KSE_EMBED_DIM + config.SVE_EMBED_DIM + config.TEE_EMBED_DIM
            
            # --- 2. 融合模块 (SE-Fusion) ---
            # reduction=8 意味着瓶颈层大小为 160/8 = 20
            self.fusion_layer = SEFusionBlock(channel=self.fusion_dim, reduction=config.SE_REDUCTION)
            
            # --- 3. 分类器 (Classifier) ---
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(self.fusion_dim, 64), # 稍微降维一下，作为缓冲
                nn.ReLU(),
                nn.Linear(64, num_classes)      # 输出 Logits
            )
        
        print(f"[TriStreamFusionModel] Initialized.")
        print(f" - Dim1 (Kinetic): {config.KSE_EMBED_DIM}")
        print(f" - Dim2 (Spatial): {config.SVE_EMBED_DIM}")
        print(f" - Dim3 (Temporal): {config.TEE_EMBED_DIM}")
        print(f" - Fusion Dim: {self.fusion_dim} (with SE-Block)")

    def forward(self, x):
        """
        前向传播
        Args:
            x (torch.Tensor): 原始骨骼数据 [Batch, 180, 33, 3]
        Returns:
            logits (torch.Tensor): 分类评分 [Batch, num_classes]
        """
        # 1. 并行提取三个维度的特征
        feat1 = self.dim1_kinetic(x)   # [Batch, 32]
        feat2 = self.dim2_spatial(x)   # [Batch, 64]
        feat3 = self.dim3_temporal(x)  # [Batch, 64]
        
        # 2. 拼接 (Concatenation)
        # [Batch, 160]
        fused_features = torch.cat((feat1, feat2, feat3), dim=1)
        
        # 3. 自适应加权 (SE-Fusion)
        # 模型会自动根据输入调整每个特征维度的权重
        # 例如: 如果是静态动作，Dim1 的权重可能会变大
        recalibrated_features = self.fusion_layer(fused_features)
        
        # 4. 分类
        logits = self.classifier(recalibrated_features)
        
        return logits

# --- 测试代码 ---
if __name__ == "__main__":
    # 模拟参数
    BATCH_SIZE = 4
    FRAMES = 180
    NODES = 33
    COORDS = 3
    
    # 实例化模型
    model = TriStreamFusionModel(num_classes=config.NUM_CLASSES)
    
    # 模拟输入数据
    dummy_input = torch.randn(BATCH_SIZE, FRAMES, NODES, COORDS)
    
    # 前向传播
    output = model(dummy_input)
    
    print("\n--- Model Integration Test ---")
    print(f"Input Shape: {dummy_input.shape}")
    print(f"Output Shape: {output.shape}") # 应为 [4, 5]
    
    # 打印一下具体的概率值看看 (经过 Softmax)
    probs = torch.softmax(output, dim=1)
    print(f"Sample Probabilities:\n{probs[0].detach().numpy()}")
    print("Test Successful.")
