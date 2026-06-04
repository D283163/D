from backend.models.llm_client import LLMClient
from backend.models.vlm_client import VLMClient

# 模型路由类：自动选择用哪个AI
class ModelRouter:
    def __init__(self):
        self.llm = LLMClient()#初始化对象
        self.vlm = VLMClient()#初始化对象


    # 核心调度方法：根据任务类型，返回对应的AI
    # modality = 任务类型（文字/图片/视频）
    def route(self, modality: str):
        # 如果是图片、视频、多模态任务 → 用视觉AI（本地Qwen）
        if modality in {"image", "video", "multimodal"}:
            return self.vlm
        # 其他情况（纯文字任务） → 用纯文本AI
        return self.llm
