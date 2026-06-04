from pathlib import Path
from PIL import Image# 读图片

# 导入配置：模型名称、阈值、设备
from backend.vision.opencv_utils import image_info#图像预处理
from backend.utils.config import (
    GROUNDING_DINO_MODEL,
    GROUNDING_DINO_BOX_THRESHOLD,
    GROUNDING_DINO_TEXT_THRESHOLD,
    get_device,
)

# GroundingDINO = 会听人话的物体检测器
# YOLO 只能认预设好的东西（人、车、杯子）；


# GroundingDINO 模型（你当前代码）
# 官方定位：零样本通用目标检测器
# 人话翻译：会听人话的万能找东西 AI
# 核心能力：
# 你说啥它找啥，不用训练、不用提前教！
# 输入图片 + 文字指令：“文字”/“红色按钮”/“猫”
# 输出：东西的坐标框（bbox）
# 对比 YOLO 的优势：
# YOLO：只能认固定的几类东西（人、车、杯子）
# DINO：万物皆可找，专门用来找文字、logo、按钮这种 YOLO 不擅长的东西
# 在你项目里的作用：
# 专门找图片里的文字区域 → 画框
class GroundingDINODetector:
    """Grounding DINO adapter using HuggingFace Transformers.

    输入自然语言 prompt，输出开放词表检测框。
    """

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or GROUNDING_DINO_MODEL# 用哪个AI模型
        self.device = get_device()# 用GPU还是CPU
        self.processor = None# 图片/文字处理工具
        self.model = None# AI模型本体

    def load(self):
        #加载GroundingDINO模型（HuggingFace开源的万能检测模型）
        if self.model is not None:
            return
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection#GroundingDINO

        # AutoProcessor
        # 商店里的 **「配套说明书 / 转换器」
        # 帮你把图片、文字转成AI能看懂的格式。
        #
        # AutoModelForZeroShotObjectDetection
        # 商店里的 **「GroundingDINO模型本体」
        # 就是你要的那个「听指令找东西」的AI大脑。


        # transformers 是HuggingFace公司做的一个 Python工具库（AI模型应用商店）
        # 它的唯一使命：让你用3行代码，就能调用全世界最牛的 Transformer模型（GPT、GroundingDINO、BERT等）
        # 超级通俗比喻你可以把它理解成：手机里的「应用商店」你想玩游戏、用工具 → 不用自己开发APP，打开应用商店 → 搜索APP → 一键安装 → 直接用对应到
        # AI：你想用GroundingDINO（找东西）、想用大模型（聊天）→ 不用自己写几万行 AI代码
        # 打开transformers库 → 输入模型名字 → 一键加载 → 直接用

        self.torch = torch#张量数值计算库
        self.processor = AutoProcessor.from_pretrained(self.model_name)#图片文字处理器模型
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_name).to(self.device)#零样本检测AI模型，不用训练，直接用
        self.model.eval()

    def detect(self, image_path: str | Path, prompt: str) -> dict:
        image_path = Path(image_path)

        try:
            self.load()
        except Exception as e:#模型加载失败
            info = image_info(image_path)#查看图片基本信息
            w = info.get("width", 100)
            h = info.get("height", 100)
            #返回一个默认框
            return {
                "backend": "stub-grounding-dino",
                "image": str(image_path),
                "prompt": prompt,
                "boxes": [{
                    "label": prompt,
                    "confidence": 0.45,
                    "bbox": [int(w * 0.25), int(h * 0.25), int(w * 0.75), int(h * 0.75)],
                }],
                "error": f"GroundingDINO not available: {e}",
                "how_to_fix": "pip install transformers torch，并确保能下载 IDEA-Research/grounding-dino-base。",
            }



        image = Image.open(image_path).convert("RGB")#打开图片，转成标准的 RGB 格式（AI 只认这个格式

        # GroundingDINO通常要求标签为小写格式且以句号结尾。
        text_labels = [[prompt.strip().lower()]]
        #把你的指令（比如文字）转成小写   GroundingDINO 模型要求：文字必须小写，才能精准识别



        # processor：把图片 + 文字打包成AI能看懂的代码
        # to(self.device)：把数据送到GPU / CPU里这一步是给AI喂数据
        inputs = self.processor(
            images=image,
            text=text_labels,
            return_tensors="pt"#返回二进制张量格式     告诉数据处理器（processor）图片和文字转换成 PyTorch 框架专用的张量格式
        ).to(self.device)


        #torch.no_grad()：关闭梯度计算 训练模式，速度更快、不占内存
        with self.torch.no_grad():
            outputs = self.model(**inputs)#self.model：GroundingDINO 大脑   模型推理
        #**解开张量格式包

        target_sizes = [image.size[::-1]]  # (h, w) [::-1]从头到尾，倒着取一遍 = 直接反转
        # 顺序序列[ 起始位置 : 结束位置 : 步长 ]



        # post_process_grounded_object_detection
        # 翻译：GroundingDINO专用后处理函数
        # post_process：后处理（AI算完结果，整理加工）
        # grounded：根据文字指令匹配
        # object_detection：目标检测（画框）
        processed = self.processor.post_process_grounded_object_detection(
            outputs,# ① AI模型算出来的**原始结果**（全是张量/数字，人看不懂）
            inputs.input_ids,# ② 你输入的文字指令（比如"文字"）的编码，用来匹配框
            threshold=GROUNDING_DINO_BOX_THRESHOLD,# ③ 框置信度阈值（比如0.3）
            text_threshold=GROUNDING_DINO_TEXT_THRESHOLD,# ④ 文字匹配阈值
            target_sizes=target_sizes,# ⑤ 图片真实尺寸（高,宽）→ 用来换算坐标
        )[0]# ⑥ 取第一个结果（因为我们只传了1张图）


        boxes = []
        for score, label, box in zip(processed["scores"], processed["labels"], processed["boxes"]):
            boxes.append({
                "label": str(label),
                "confidence": float(score.detach().cpu()),
                "bbox": [float(x) for x in box.detach().cpu().tolist()],#推理时（只识别、不训练），必须用 detach() 去掉 AI 的计算跟踪，才能把模型输出转成普通数字使用！
            })
        #detach = 拆开、脱离在你的代码里，它的作用是：把AI计算出来的「张量数据」，从PyTorch的计算跟踪链条里拆下来，变成纯数值，让你能转成普通数字使用。
        #cpu可以就是电脑可以读取的数据
        """ PyTorch会给所有AI计算自动记一本账，记录：比如说梯度
        这个数字是怎么算出来的
        每一步的计算关系
        方便后续修改 / 训练
        AI模型
        这个记账的过程，就叫计算跟踪链条。
        2.
        什么时候需要它？只有训练AI的时候才需要！ 比如你要教GroundingDINO认新东西，就必须靠这个记账本调整模型。
        3.
        你的代码里，它完全没用！
        你现在做的是：
        ✅ 用AI识别东西（推理 / 检测）
        ❌ 不训练AI"""

        # 只要你用PyTorch做数学计算，它就会强制记录过程
        # 你用了 GroundingDINO 模型 → 必须用 PyTorch
        # PyTorch 计算出的结果 → 自动带跟踪链条（为训练准备）
        # 你不需要训练 → 必须用 detach() 删掉这个记录，才能转成普通数字

        return {
            "backend": "transformers-grounding-dino",
            "model": self.model_name,
            "image": str(image_path),
            "prompt": prompt,
            "boxes": boxes,
        }
