import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

APP_NAME = os.getenv("APP_NAME", "OmniEngineer Copilot")
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./data/uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "memory").lower()
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION_PREFIX = os.getenv("QDRANT_COLLECTION_PREFIX", "omni")

DEVICE = os.getenv("DEVICE", "auto")

TEXT_EMBEDDING_BACKEND = os.getenv("TEXT_EMBEDDING_BACKEND", "hash").lower()
TEXT_EMBEDDING_MODEL = os.getenv("TEXT_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
IMAGE_EMBEDDING_BACKEND = os.getenv("IMAGE_EMBEDDING_BACKEND", "clip").lower()
CLIP_MODEL = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")

YOLO_WEIGHTS = os.getenv("YOLO_WEIGHTS", "yolo11n.pt")
YOLO_CONF = float(os.getenv("YOLO_CONF", "0.25"))

GROUNDING_DINO_MODEL = os.getenv("GROUNDING_DINO_MODEL", "IDEA-Research/grounding-dino-base")
GROUNDING_DINO_BOX_THRESHOLD = float(os.getenv("GROUNDING_DINO_BOX_THRESHOLD", "0.35"))
GROUNDING_DINO_TEXT_THRESHOLD = float(os.getenv("GROUNDING_DINO_TEXT_THRESHOLD", "0.25"))

SAM_MODEL_TYPE = os.getenv("SAM_MODEL_TYPE", "vit_b")#vit_b = Vision Transformer Base   SAM 的基础版模型（体积小、速度快、普通电脑就能跑）
SAM_CHECKPOINT = os.getenv("SAM_CHECKPOINT", "./weights/sam_vit_b_01ec64.pth")#指定 SAM 训练好的 AI 大脑文件路径

OCR_BACKEND = os.getenv("OCR_BACKEND", "paddle").lower()
OCR_LANG = os.getenv("OCR_LANG", "ch")

VLM_PROVIDER = os.getenv("VLM_PROVIDER", "mock").lower()
QWEN_VL_MODEL = os.getenv("QWEN_VL_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
OPENAI_COMPATIBLE_BASE_URL = os.getenv("OPENAI_COMPATIBLE_BASE_URL", "https://api.deepseek.com/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", "deepseek-v4-pro")


"""一、CUDA：AI 模型的 "超级加速器"
1. 最直白的定义
CUDA 是 NVIDIA 显卡专属的 "并行计算平台"，简单说就是：
它是一座桥梁，让原本只能用来打游戏、画图的 NVIDIA 显卡，能用来跑 AI 模型，并且速度比 CPU 快 10-100 倍
2. 为什么 AI 离不开 CUDA？
AI 模型的核心是矩阵乘法（比如千问 VL 看图时，要对图片的几百万个像素同时做计算），而 CPU 和 GPU 的设计完全不同：
CPU：像 4-8 个博士，擅长处理复杂逻辑、串行任务，但人少，干不了大量重复活
GPU：像 1000-10000 个小学生，每个人只会做简单计算，但人多，能同时干几万件事
CUDA 就是让这一万个小学生能同时、有序地干活的指挥系统，专门用来加速 AI 这种 "大量重复计算" 的任务。
3. 对应你代码里的场景
你代码里的 get_device() 函数，第一优先级就是检测 CUDA：
python运行
if torch.cuda.is_available():
    return "cuda"  # 有 NVIDIA 显卡，优先用 CUDA 加速
有 NVIDIA 显卡 → 用 CUDA，千问 VL 3B 模型推理一张图只要 0.5-1 秒
没有 NVIDIA 显卡 → 用 CPU，推理一张图要 10-30 秒，甚至更慢

二、两个 Auto 模式：完全不同的两个东西！
你代码里有两个 auto，作用天差地别，很多人都会搞混：
表格
Auto 模式	出现位置	核心作用
DEVICE="auto"	config.py 配置文件	自动选最快的硬件设备（显卡 / CPU）
device_map="auto"	加载模型时的参数	自动把大模型拆分到不同硬件上
1. 第一个 Auto：DEVICE="auto"（硬件自动选择）                               #查看硬件哪个快
作用
自动检测你的电脑有什么硬件，优先用最快的那个，不用你手动写死用 CPU 还是 GPU。
检测顺序（你的代码里就是这么写的）
plaintext
1. 有没有 NVIDIA 显卡？→ 有就用 cuda（最快）
2. 有没有苹果 M 系列芯片？→ 有就用 mps（次快）
3. 都没有 → 用 cpu（最慢，但保证能跑）
通俗比喻
就像你出门：
有车（CUDA）就开车
没车有电动车（MPS）就骑电动车
都没有就走路（CPU）
对应你代码里的配置
python
运行
# config.py 里的默认配置
DEVICE = os.getenv("DEVICE", "auto")
你不用改任何代码，程序会自动适配你的电脑
如果你想强制用 CPU，只要把 .env 文件里的 DEVICE=cpu 就行

2. 第二个 Auto：device_map="auto"（模型自动分配）                             #查看显存够不够
作用
解决 "大模型太大，一张显卡放不下" 的问题，自动把模型的不同层，分配到不同的硬件上。
它具体做什么？
当你加载一个大模型（比如千问 VL 7B、Llama 3 8B）时：
先检测你的显卡有多少显存
把模型的前几层放到显卡上，直到显卡显存满了
剩下的层放到 CPU 内存里
如果 CPU 内存也满了，就放到硬盘的虚拟内存里（速度会变慢，但至少能跑）"""
def get_device() -> str:
    if DEVICE != "auto":
        return DEVICE
    try:
        import torch
        # 第一优先级：NVIDIA显卡（CUDA，最快）
        if torch.cuda.is_available():
            return "cuda"
        # 第二优先级：苹果M系列芯片（MPS，次快）
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        # 任何错误（没装torch、torch版本太老）都直接跳过
        pass
    # 3. 终极兜底：用CPU（最慢，但100%能跑）
    return "cpu"
