from __future__ import annotations

from pathlib import Path
import hashlib
import numpy as np
from PIL import Image#python的图像处理库   给AI模型喂图Pillow


"""CLIP = Contrastive Language-Image Pre-training
中文：对比式图文预训练模型（OpenAI 出品）
一句话：能看懂文字、看懂图片，并且知道「文字和图片像不像」的 AI。
1、通俗大白话
Qwen-VL：看图说话（图→文字描述）
CLIP：图文配对（文字↔图片算相似度）
举例：
输入文字：黑猫
CLIP 把「黑猫」转一串数字向量
再把一堆图片（黑猫、小狗、汽车）各自转向量
算法算距离：黑猫图片向量和文字向量距离最近 → 筛选出来
这就是以文搜图。"""
from backend.utils.config import CLIP_MODEL, IMAGE_EMBEDDING_BACKEND, get_device


class ImageEmbedding:
    """Image/text embedding for cross-modal retrieval.

    默认尝试加载 HuggingFace CLIP；失败时回退到 hash embedding。
    重要：以文搜图时必须用 CLIP 的 text encoder，而不是普通文本 embedding。
    """

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.backend = IMAGE_EMBEDDING_BACKEND
        self.device = get_device()
        self.model = None
        self.processor = None

        if self.backend == "clip":
            try:
                import torch
                from transformers import CLIPModel, CLIPProcessor
                self.torch = torch
                self.model = CLIPModel.from_pretrained(CLIP_MODEL).to(self.device)
                self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
                self.model.eval()
                self.dim = int(self.model.config.projection_dim)
            except Exception as e:
                print(f"[ImageEmbedding] CLIP load failed, fallback to hash: {e}")
                self.backend = "hash"

    def embed_image(self, image_path: str | Path) -> list[float]:
        if self.backend == "clip" and self.model is not None:
            image = Image.open(image_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                feats = self.model.get_image_features(**inputs)
                feats = feats / feats.norm(dim=-1, keepdim=True)
            return feats[0].detach().cpu().float().numpy().tolist()

        return self._hash_bytes(Path(image_path).read_bytes() if Path(image_path).exists() else str(image_path).encode())

    def embed_text_for_image_search(self, text: str) -> list[float]:
        if self.backend == "clip" and self.model is not None:
            inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(self.device)
            with self.torch.no_grad():
                feats = self.model.get_text_features(**inputs)
                feats = feats / feats.norm(dim=-1, keepdim=True)
            return feats[0].detach().cpu().float().numpy().tolist()

        return self._hash_bytes(text.encode("utf-8"))

    def _hash_bytes(self, data: bytes) -> list[float]:
        digest = hashlib.sha256(data).digest()
        vec = np.zeros(self.dim, dtype=np.float32)
        for i, b in enumerate(digest):
            vec[i % self.dim] += float(b)
        norm = np.linalg.norm(vec)#NumPy库的方法，线性代数的取模运算。    比如np.zero_like()
        if norm > 0:
            vec = vec / norm
        return vec.tolist()
