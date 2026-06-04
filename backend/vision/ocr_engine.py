from pathlib import Path

from backend.utils.config import OCR_BACKEND, OCR_LANG#拿两个配置：用PaddleOCR + 识别中文

# 一个 OCR 工具类
# 作用：传入一张图片 → 调用 PaddleOCR 识别文字 → 返回识别出的文字、位置、可信度
class OCREngine:
    """OCR adapter.

    默认尝试 PaddleOCR，失败则回退空结果。
    """

    def __init__(self):
        self.backend = OCR_BACKEND# 记录用什么OCR（paddle）
        self.engine = None# OCR引擎初始为空，还没加载

    def load(self):
        if self.engine is not None:# 已经加载过了，直接跳过
            return
        if self.backend == "paddle":# 如果配置用paddle
            from paddleocr import PaddleOCR# 导入PaddleOCR库   库都是类
            self.engine = PaddleOCR(use_angle_cls=True, lang=OCR_LANG)# 启动OCR引擎

    # 懒加载：只有要识别文字时，才启动OCR引擎
    # 支持文字方向自动纠正（歪的文字也能识别）
    # 支持配置语言（中文 / 英文）


    def read_text(self, image_path: str | Path) -> dict:
        image_path = Path(image_path)#对象化

        try:
            self.load()
        except Exception as e:
            return {
                "image": str(image_path),
                "text": "",
                "backend": "stub-ocr",
                "error": f"OCR unavailable: {e}",
                "how_to_fix": "pip install paddleocr paddlepaddle，或设置 OCR_BACKEND=stub。",
            }



        # @deprecated("Please use `predict` instead.")
        # def ocr(self, img, **kwargs):
        #     return self.predict(img, **kwargs)
        # 去看这张图片（str(image_path)），
        # 如果文字是歪的，自动转正（cls = True），
        result = self.engine.ocr(str(image_path), cls=True)#提取文字

        lines = [] # 存识别的文字
        boxes = []# 存文字的位置+分数

        for page in result or []:
            for item in page or []:
                box, rec = item# box=文字位置坐标，rec=文字+分数
                text, score = rec# 拆分出：文字内容 + 可信度
                lines.append(text)
                boxes.append({"box": box, "text": text, "score": float(score)})

        return {
            "image": str(image_path),
            "text": "\n".join(lines),
            "items": boxes,
            "backend": "paddleocr",
        }
