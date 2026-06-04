from pathlib import Path#Path类

from backend.vision.opencv_utils import image_info, draw_boxes
from backend.utils.config import YOLO_WEIGHTS, YOLO_CONF# 配置文件：模型权重路径、置信度阈值

# 这是一个YOLO 模型的包装类：
# 加载 YOLO 权重文件
# 输入图片 → 输出目标检测框 / 分割掩码
# 模型加载失败时，自动生成占位框（不报错）
# 自动绘制检测可视化图片
# 返回统一格式的结果（和你之前的 DINO/SAM 代码兼容）


#作为多模态工程系统中的目标检测工具，负责从图片或视频中提取结构化视觉信息，包括目标类别、位置和置信度；这些结果可以继续交给 VLM 做语义解释，交给 SAM 做精确分割，交给 RAG 检索相关知识，交给 Agent 做后续决策。


"""YOLO 适合什么场景
     适合                                              不适合
固定类别检测，比如人、车、按钮、设备、缺陷。         用户任意说一个新概念，模型未训练过时不一定能识别。
实时检测，视频处理，部署到工程系统。                需要精确轮廓时，仅 bbox 不够。
自定义数据训练，形成业务专用检测器。                开放词表理解和复杂视觉推理不是 YOLO 的强项


YOLO 检测模型：生成 bbox、类别、置信度
YOLO 分割模型：生成 bbox、类别、置信度、mask
YOLO 姿态模型：生成 bbox、类别、关键点
YOLO 跟踪模式：生成 track id、轨迹
YOLO 训练过程：生成 best.pt、评估指标、训练曲线
YOLO 部署过程：生成 ONNX、TensorRT 等部署模型

#检测模型    后续可以用自己的数据集训练
yolo11n.pt 是 Ultralytics YOLO11 系列的 Nano（超轻量）目标检测预训练模型，专为快速通用物体检测设计，后缀.pt表示 PyTorch 权重文件格式。
核心定位：只输出矩形框 (bbox)、类别标签和置信度，不生成像素级掩码 / 精确轮廓
"""

class YOLODetector:
    """Ultralytics YOLO adapter.

    支持：
    - detection: yolo11n.pt / yolov8n.pt
    - segmentation: yolo11n-seg.pt / yolov8n-seg.pt
    - pose: yolo11n-pose.pt / yolov8n-pose.pt
    """

    def __init__(self, weights_path: str | None = None):
        self.weights_path = weights_path or YOLO_WEIGHTS# 权重路径：传参优先，否则用配置文件
        self.model = None# 模型对象初始为空（懒加载）

    def load(self):
        if self.model is not None:
            return# 模型已加载，直接返回


        """ultralytics是工程框架  YOLO是网络结构 yaml格式文件   训练与推理模型"""
        from ultralytics import YOLO# 用到时才导入（避免启动慢）
        self.model = YOLO(self.weights_path)# 加载YOLO模型权重  pytorch二进制张量文件几千万个浮点数


    def detect(self, image_path: str | Path, save_vis: bool = True) -> dict:

        image_path = Path(image_path)# 统一转Path对象

        try:
            self.load()
        except Exception as e:#有错误
            info = image_info(image_path)#返回的是字典

            #从字典里拿参数parm
            w = info.get("width", 100)#从 info 里拿图片真实宽度拿不到（图片损坏 / 函数异常）→ 宽度默认用 100
            h = info.get("height", 100)

            return {
                "backend": "stub-yolo",
                "image": str(image_path),
                "boxes": [{
                    "label": "demo_object",
                    "confidence": 0.50,
                    "bbox": [int(w * 0.2), int(h * 0.2), int(w * 0.6), int(h * 0.6)],
                }],
                "error": f"Ultralytics YOLO not available: {e}",
                "how_to_fix": "pip install ultralytics，并确认 YOLO_WEIGHTS 可下载或本地存在。",
            }

        #.predict()YOLO官方库自带的推理 / 预测方法  功能：输入图片 → 模型识别物体 → 输出检测结果
        results = self.model.predict(str(image_path), conf=YOLO_CONF, verbose=False)
        boxes = []
        masks = []


        for r in results: #遍历模型返回的所有结果（支持批量图片，单张图就循环1次）

            # 2. 获取类别名称字典：{0: "人", 1: "汽车", 2: "狗"...}
            names = r.names

            # 3. 判断：这张图有没有检测到框？有就继续解析
            if r.boxes is not None:

                # 4. 遍历每一个检测到的目标框
                for b in r.boxes:
                    # 5. 获取类别编号（0、1、2...），转成整数
                    cls = int(b.cls[0])
                    # 6. 获取置信度（0~1），转成浮点数
                    conf = float(b.conf[0])
                    # 7. 获取框坐标 [x1, y1, x2, y2]
                    # 模型输出是PyTorch张量 → 转成普通列表
                    xyxy = b.xyxy[0].detach().cpu().tolist()

                    # 8. 组装成【统一标准格式】的字典，添加到boxes列表
                    boxes.append({
                        "label": names.get(cls, str(cls)),# 类别名称：人/汽车
                        "confidence": conf,# 置信度：0.85
                        "bbox": [float(x) for x in xyxy],# 框坐标  把这 4 个坐标值，挨个转换成浮点数（小数格式）
                    })


            # 1. 安全判断：是否存在分割掩码
            if getattr(r, "masks", None) is not None and r.masks is not None:
                # 2. 遍历每个掩码的轮廓坐标（xy = 多边形的x/y坐标点集合）
                for i, polygon in enumerate(r.masks.xy):
                    # 3. 把掩码信息存入列表，格式标准化
                    masks.append({
                        "index": i,
                        "polygon": [[float(x), float(y)] for x, y in polygon],
                    })


        # 1. 初始化可视化图片路径为 None（默认没有可视化图）
        vis_path = None
        # 2. 两个条件同时满足，才执行画图：
        #    - save_vis=True：用户要求保存可视化图片
        #    - boxes 不为空：确实检测到了目标框
        if save_vis and boxes:
            try:
                # 3. 调用工具函数 draw_boxes：在原图上画检测框，返回保存的路径
                # 4. 把 Path 对象转成字符串路径，赋值给 vis_path
                vis_path = str(draw_boxes(image_path, boxes))
            except Exception:
                # 5. 万一画图失败（比如图片损坏），直接忽略，路径保持 None
                vis_path = None

        return {
            "backend": "ultralytics-yolo",
            "weights": self.weights_path,
            "image": str(image_path),
            "boxes": boxes,
            "masks": masks,
            "visualization": vis_path,
        }
