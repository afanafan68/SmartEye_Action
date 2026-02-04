'''
config.py
======================================
该项目所有的参数配置都在里面
======================================
'''
import os

# 获取当前项目根目录 (即 config.py 文件所在的文件夹)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# YOLO 模型权重文件路径
# 相对路径: ./weights/best.pt
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "weights", "best.pt")

# 待处理的课堂视频路径(用于测试)
# 相对路径: ./videos/classroom_test.mp4
VIDEO_PATH = os.path.join(BASE_DIR, "videos", "80test_trimmed_10min.mp4")

# 学生独立完整视频保存目录
# 相对路径: ./output/student_full
SAVE_PATH_ROOT = os.path.join(BASE_DIR, "output", "student_full")

# 最终切片保存目录
# 存放进一步将学生视频切割成 6s 片段后的文件
# 相对路径: ./output/student_clips_6s
SEGMENT_OUTPUT_DIR = os.path.join(BASE_DIR, "output", "student_clips_6s")

# MediaPipe 骨架特征数据保存目录
# 相对路径: ./output/features
FEATURE_OUTPUT_DIR = os.path.join(BASE_DIR, "output", "features")

# 当模型认为该物体是人的概率大于此值时，才会被采纳。
CONF_THRESHOLD = 0.5

# 空间位置匹配阈值 (像素 px)
# 在进行周期性校准时，新检测到的框中心点与旧框中心点的最大允许距离。
MATCH_DISTANCE_THR = 80

# 宽度扩充比例 (0.0 - 1.0)
# 在 YOLO 检测出的边框基础上，左右各向外扩充宽度的比例。
EXPAND_RATIO_W = 0.2

# 高度扩充比例 (0.0 - 1.0)
# 在 YOLO 检测出的边框基础上，上下各向外扩充高度的比例。
EXPAND_RATIO_H = 0.15

# 切片时长 (秒)
# 含义：最终生成的短视频片段长度。
SEGMENT_DURATION = 6

# ======================================================================================
#                               MediaPipe 参数
# 模型复杂度 (0=Lite, 1=Full, 2=Heavy)
# 1 为平衡模式，适合大部分桌面端应用
MP_MODEL_COMPLEXITY = 1

# 检测置信度阈值
# 如果第一帧检测人体的置信度低于此值，将视为未检测到
MP_MIN_DETECTION_CONFIDENCE = 0.5

# 追踪置信度阈值
# 如果后续帧的追踪置信度低于此值，将重新运行检测
MP_MIN_TRACKING_CONFIDENCE = 0.5

# 定义需要保留的关键点索引 (0 到 24)
# 0-10: 脸部 | 11-12: 肩 | 13-16: 臂/腕 | 17-22: 手 | 23-24: 髋
# 25-32 (腿脚) 被丢弃以消除遮挡噪声
UPPER_BODY_INDICES = list(range(0, 25))

# ======================================================================================
#                               KineticStatEncoder 参数 (运动统计编码器)

# 骨骼点分组定义 (MediaPipe Indices)
# 头部: 0~10
KSE_IDX_HEAD = list(range(0, 11))
# 躯干+手臂上段: 11-16, 23, 24
KSE_IDX_TORSO = [11, 12, 13, 14, 15, 16, 23, 24]
# 左手手指: 17, 19, 21
KSE_IDX_HAND_L = [17, 19, 21]
# 右手手指: 18, 20, 22
KSE_IDX_HAND_R = [18, 20, 22]

# 分组名称列表
KSE_GROUPS = ['head', 'torso', 'hand_l', 'hand_r']

# 时间间隔 (Steps)
# 用于计算不同时间跨度下的位移
KSE_STEPS = [2, 5]

# 输入维度
# 每个骨骼点的坐标维度 (通常为 2 或 3)
KSE_INPUT_DIM = 3

# 输出嵌入维度
# MLP 输出的特征向量维度 (用于后续融合)
KSE_EMBED_DIM = 32

# MLP 隐藏层维度
KSE_HIDDEN_DIM = 64

# Dropout 概率
# 防止过拟合
KSE_DROPOUT = 0.2

# ======================================================================================
#                               SpatialVectorEncoder 参数 (空间图向量编码器)

# 输入坐标维度
# 3 for x, y, z
SVE_INPUT_DIM = 3

# 输出特征维度
SVE_EMBED_DIM = 64

# 定义上半身关键骨骼连接 (基于 MediaPipe Pose Indices)
# 格式: (Start_Index, End_Index)
SVE_BONE_PAIRS = [
    (11, 12), # Left Shoulder -> Right Shoulder (胸廓宽度/方向)
    (11, 23), # Left Shoulder -> Left Hip (左躯干)
    (12, 24), # Right Shoulder -> Right Hip (右躯干)
    (23, 24), # Left Hip -> Right Hip (盆骨)
    (11, 13), # Left Shoulder -> Left Elbow (左大臂)
    (13, 15), # Left Elbow -> Left Wrist (左小臂)
    (12, 14), # Right Shoulder -> Right Elbow (右大臂)
    (14, 16), # Right Elbow -> Right Wrist (右小臂)
    (15, 17), # Left Wrist -> Left Pinky (左手掌方向)
    (16, 18), # Right Wrist -> Right Pinky (右手掌方向)
    (11, 0),  # Left Shoulder -> Nose (辅助头部方向)
    (12, 0),  # Right Shoulder -> Nose (辅助头部方向)
]

# Attention 层隐藏维度
SVE_ATTENTION_HIDDEN_DIM = 64

# Conv1d 隐藏通道数 (层1)
SVE_CONV1_OUT_CHANNELS = 64

# Conv1d 隐藏通道数 (层3)
SVE_CONV2_OUT_CHANNELS = 128

# 卷积核大小
SVE_KERNEL_SIZE = 3

# Padding
SVE_PADDING = 1

# MaxPool 核心大小
SVE_POOL_KERNEL_SIZE = 2
# 核大小
SVE_KERNEL_SIZE = 3

# Padding
SVE_PADDING = 1

# MaxPool 心
SVE_POOL_KERNEL_SIZE = 2

# ======================================================================================
#                               TemporalEvolutionEncoder 参数 (时序演变编码器)

# 骨骼点数量
TEE_INPUT_NODES = 25

# 坐标维度
TEE_INPUT_COORDS = 3

# LSTM 隐藏层维度
TEE_HIDDEN_SIZE = 128

# LSTM 堆叠层数
TEE_NUM_LAYERS = 2

# 输出特征维度
TEE_EMBED_DIM = 64

# Dropout 概率 (当层数 > 1 时)
TEE_DROPOUT = 0.3

# ======================================================================================
#                               TriStreamFusionModel 参数 (三流融合模型)

# 分类类别数
# 默认 5: 听课, 左顾右盼, 玩东西, 说话, 写字
NUM_CLASSES = 5

# 全连接层的 Dropout 比率
TSF_DROPOUT = 0.2

# SE-Fusion 模块 reduction 比例
SE_REDUCTION = 8

# ======================================================================================
#                               Action-5 Dataset Configuration
# 训练集视频根目录
ACTION_DATASET_PATH = os.path.join(BASE_DIR, "videos", "Action-5")

# 训练集特征保存目录
TRAIN_FEATURE_OUTPUT_DIR = os.path.join(BASE_DIR, "output", "features_train")

# ===================================================================================
#                                  NTU config
KINECT_CONFIG = {
    'num_nodes': 25,
    # 1. 运动统计分支的索引
    'indices': {
        'head': [3, 2, 20],      # Head, Neck, SpineShoulder
        'torso': [20, 1, 0, 4, 8], # SpineShoulder, SpineMid, SpineBase, L/R Shoulder
        'hand_l': [5, 6, 7, 21, 22], # L-Elbow, Wrist, Hand, Tip, Thumb
        'hand_r': [9, 10, 11, 23, 24] # R-Elbow ...
    },
    # 2. 空间向量分支的骨骼对 (Start, End)
    'bone_pairs': [
        (20, 3),  # SpineShoulder -> Head (Neck)
        (4, 8),   # L-Shoulder -> R-Shoulder
        (20, 4),  # Spine -> L-Shoulder
        (20, 8),  # Spine -> R-Shoulder
        (4, 5),   # L-Shoulder -> L-Elbow
        (5, 6),   # L-Elbow -> L-Wrist
        (6, 7),   # L-Wrist -> L-Hand
        (8, 9),   # R-Shoulder -> R-Elbow
        (9, 10),  # R-Elbow -> R-Wrist
        (10, 11), # R-Wrist -> R-Hand
        (0, 1),   # SpineBase -> SpineMid
        (1, 20)   # SpineMid -> SpineShoulder
    ],
    # 3. 时序分支的 Hip 索引 (用于归一化)
    'hip_indices': [0, 0] # Kinect 的 0 号点就是 SpineBase (骨盆中心)，所以左右都写 0 即可
}