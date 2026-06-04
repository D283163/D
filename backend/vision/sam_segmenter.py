from pathlib import Path
import cv2
import numpy as np

from backend.utils.config import SAM_CHECKPOINT, SAM_MODEL_TYPE, get_device

# GroundingDINO 负责：给物体画「矩形框」
# SAM (Segment Anything) 负责：根据框，精准抠出物体的「真实轮廓」
# （不是死板的矩形，是贴合边缘的轮廓，专业名叫 Mask 掩码）
class SAMSegmenter:
    """SAM adapter.

    若 SAM_CHECKPOINT 存在并已安装 segment-anything，则使用真实 SAM。
    否则回退到矩形 mask，占位但不阻断流程。
    """

# """self.device = get_device()
# 自动检测电脑有没有 NVIDIA GPU
# 有 → 用 cuda（加速计算）
# 没有 → 用 cpu
# 👉 完全自动化，不需要你传任何参数
#
# self.predictor = None
# 和你 YOLO 类的 self.model = None 一模一样：
# 初始化时不创建预测器（节省内存）
# 后面调用 load() 方法时再赋值
# 👉 延迟加载，纯内部逻辑"""
    def __init__(self):
        self.device = get_device()
        self.predictor = None



    def load(self):
        if self.predictor is not None:
            return

        checkpoint = Path(SAM_CHECKPOINT)#对象化
        if not checkpoint.exists():
            raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint}")


       # 用到才加载PyTorch和SAM库
        import torch
        from segment_anything import sam_model_registry, SamPredictor#模型注册函数，模型分割函数（使用sam模型）

        # sam_model_registry = SAM官方的模型菜单 / 注册表里面存着：vit_b / vit_l / vit_h三种模型的创建方法
        # (checkpoint = str(checkpoint))= 给选中的模型装上训练好的大脑（权重文件）将路径对象str
        sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=str(checkpoint))

        sam.to(device=self.device)#把 SAM 模型（AI 大脑）搬到 GPU 或 CPU 上运行

        self.predictor = SamPredictor(sam)#给 SAM 模型套一个「简易操作工具」，不用写底层代码，直接调用分割功能
        self.torch = torch



    # 定义分割函数：输入图片路径、检测框（DINO给的），返回结果字典
    #调用下面两个有模型与无模型分割函数
    def segment(self, image_path: str | Path, boxes: list[dict] | None = None) -> dict:
        image_path = Path(image_path)
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            return {"error": "cannot read image", "image": str(image_path)}

        boxes = boxes or []

        try:
            self.load()
            return self._segment_with_sam(image_path, img_bgr, boxes)
        except Exception as e:
            fallback = self._segment_stub(image_path, img_bgr, boxes)
            fallback["error"] = f"SAM unavailable: {e}"
            fallback["how_to_fix"] = "下载 SAM checkpoint 到 SAM_CHECKPOINT，并安装 segment-anything。"
            return fallback





#内部函数

    #输入：图片 + GroundingDINO给的检测框 → 输出：物体的精准轮廓掩码（黑白图）+ 绿色叠加效果图
    def _segment_with_sam(self, image_path: Path, img_bgr, boxes: list[dict]) -> dict:

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)#COLOR_BGR2RGB是RGB图

        self.predictor.set_image(img_rgb)#告诉SAM：要分割这张图

        #获取图片的高度h、宽度w
        h, w = img_bgr.shape[:2]
        if not boxes:
            #如果没传入任何检测框，就默认用图片中心的框（防止报错）
            boxes = [{"bbox": [w * 0.25, h * 0.25, w * 0.75, h * 0.75], "label": "center"}]


        #把DINO给的框 → 转成 PyTorch 张量（AI只认这个格式！）
        input_boxes = self.torch.tensor(
            [b["bbox"] for b in boxes],
            device=self.predictor.device,
            dtype=self.torch.float,#float32
        )

        #把框的坐标转换成SAM模型能看懂的格式
        transformed_boxes = self.predictor.transform.apply_boxes_torch(input_boxes, img_rgb.shape[:2])
        # self.predictor.transform   SAM自带的坐标转换器（官方工具，不用自己写）
        # apply_boxes_torch   SAM专门给PyTorch张量格式的框做坐标转换


        #生成分割掩码
        #predict = 预测 / 分割torch = PyTorch专用（只能接收PyTorch张量数据）
        #redict_torch合起来：基于PyTorch张量的分割预测函数
        masks, scores, logits = self.predictor.predict_torch(
            point_coords=None, # 不使用鼠标打点，只用框
            point_labels=None, # 不需要额外标签，只用框
            boxes=transformed_boxes,# 输入转换好的检测框（DINO给的） SAM模型看得懂的格式
            multimask_output=False, # 一个框只生成1个掩码（简单模式）
        )

        # 处理并保存每一个掩码图
        # 掩码 = 一张黑白二值图片
        # 白色：你想要的目标（比如图片里的文字） 黑色：无关的背景     不是死板的矩形框，是贴合物体边缘的精准轮廓
        # 作用：把文字从背景里完美抠出来，给OCR识别用（无干扰、精度极高）    真正生成掩码的是「解码器」
        mask_paths = []
        for i, mask in enumerate(masks):

            # 把 AI 专用的张量去掉梯度，转到电脑看懂的cpu数据，把 PyTorch 张量转换成 Python numpy通用的数组（转换成图片标准格式（0~255 的整数）） → 模型输出的掩码是 0（背景） 和 1（目标），乘以 255 变成
            # 0（黑色） 和 255（白色），生成标准黑白掩码图
            #NumPy（NumericalPython）就是Python官方认证的「核心数值计算库」
            mask_np = mask[0].detach().cpu().numpy().astype("uint8") * 255

            # 生成掩码图片的保存路径  with_name是改名字
            out = image_path.with_name(f"{image_path.stem}_sam_mask_{i}.png")

            # 用 OpenCV 把黑白掩码图片保存到电脑里
            cv2.imwrite(str(out), mask_np)

            # 把刚保存的图片路径，存到列表里，后面要用
            mask_paths.append(str(out))


        # 生成绿色半透明叠加效果图（方便看分割结果）
        overlay_path = self._make_overlay(image_path, img_bgr, mask_paths)

        return {
            "backend": "segment-anything",
            "image": str(image_path),
            "mask_paths": mask_paths,
            "overlay": overlay_path,
            "scores": [float(s.detach().cpu()) for s in scores.flatten()],#分割置信度
        }
        #flatten = 展平 / 压平作用：把多维的张量 / 数组，强行压成「一维的直线」  否则遍历出错
        #s.detach()：撕掉训练标签（去掉计算跟踪链）
        #s.cpu()：从 GPU 搬到 CPU（变成电脑能读的数据）



#简化版 SAM 分割替代函数，用矩形框直接生成二值掩码
    def _segment_stub(self, image_path: Path, img_bgr, boxes: list[dict]) -> dict:
        h, w = img_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)#mask = np.zeros(...)：生成和原图同尺寸的纯黑图片（0 = 黑），np.uint8是 OpenCV 标准像素格式（0-255）

        if not boxes:
            boxes = [{"bbox": [w * 0.25, h * 0.25, w * 0.75, h * 0.75]}]

        for b in boxes:
            #DINO模型检测出来的框
            x1, y1, x2, y2 = [int(v) for v in b.get("bbox", [0, 0, w, h])]
            # 裁剪坐标防止越界，然后在掩码上画白色矩形（255=白）
            mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 255#255白框

        out = image_path.with_name(image_path.stem + "_mask_stub.png")
        cv2.imwrite(str(out), mask)
        overlay = self._make_overlay(image_path, img_bgr, [str(out)])
        return {
            "backend": "stub-sam",
            "image": str(image_path),
            "mask_paths": [str(out)],
            "overlay": overlay,
        }

    def _make_overlay(self, image_path: Path, img_bgr, mask_paths: list[str]) -> str:

        #复制一份原图，避免修改原始图片（保护原图）
        overlay = img_bgr.copy()
        for m in mask_paths:
            # 读取掩码图 → 灰度图（只有黑、白两种颜色）
            mask = cv2.imread(m, cv2.IMREAD_GRAYSCALE)#cv2.IMREAD_GRAYSCALE 是 OpenCV 读取图片的「灰度模式」
            """v2.imread() 读取的图片，本质根本不是 “图片文件”，而是一个 NumPy 三维数组："""
            # cv2.IMREAD_GRAYSCALE读取图片时直接读成灰度图（一步到位）
            # cv2.COLOR_BGR2GRAY读取图片后  把彩色图 → 手动转成灰度图（两步操作）

            if mask is None:
                continue


            # 创建一张和原图**大小完全一样**的纯黑图片   将RGB图转变成数组
            colored = np.zeros_like(img_bgr)#np.zeros_like()：NumPy 核心函数，生成全 0 数组



            """OpenCV的颜色通道顺序是
            BGR（蓝→绿→红）
            索引对应：
            0 = 蓝色通道
            1 = 绿色通道
            2 = 红色通道"""
            # 把掩码的白色部分，染成【绿色】
            # OpenCV颜色顺序：BGR → 第1个通道是绿色
            #(高度Height, 宽度Width, 通道Channel)
            colored[:, :, 1] = mask#把整张图片的「绿色通道」，直接用黑白掩码的数值填满        colored 从一张纯黑图片变成了一张 黑底、只有分割区域是绿色 的图片！



            # 核心：半透明叠加！
            # overlay = 原图(100%不透明) + 绿色掩码(35%透明)
            """图像加权融合两张图片按自定义的「透明度 / 比重」混合成一张新图片  cv2.addWeighted(图1, 图1权重, 图2, 图2权重, 亮度偏移)
               最终图片 = 图片1 × 权重1 + 图片2 × 权重2 + 亮度偏移值"""
            overlay = cv2.addWeighted(overlay, 1.0, colored, 0.35, 0)

        # 生成保存路径：原文件名 + _overlay.png
        out = image_path.with_name(image_path.stem + "_overlay.png")

        # 保存最终的效果图
        cv2.imwrite(str(out), overlay)
        return str(out)



"""补充知识：
1.dtype → 属性（定类型 / 看类型）
全称：data type = 数据类型
核心：给数组「规定 / 查看」它存什么数字

2.astype() → 方法（改类型）
含义：array type convert = 转换数组的数据类型"""