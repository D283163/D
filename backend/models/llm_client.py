import requests

from backend.utils.config import OPENAI_COMPATIBLE_BASE_URL, OPENAI_API_KEY


class LLMClient:
    """LLM client.

    默认 Mock。若设置 OPENAI_COMPATIBLE_BASE_URL 和 OPENAI_API_KEY，则调用兼容 OpenAI 的 chat/completions。
    """

    # def __init__(self)    全部内部自动配置，不用外部传值     自动获取设备、延迟初始化
    # def __init__(self, provider, model)    需要外部自定义配置初始化，灵活切换
    def __init__(self, provider: str = "auto", model: str = "deepseek_v4_pro"):#初始化变量
        self.provider = provider
        self.model = model

    def generate(self, prompt: str) -> str:

        # 第一步：检查 → 有没有填 大模型接口地址 + 密钥
        if OPENAI_COMPATIBLE_BASE_URL and OPENAI_API_KEY:
            try:
                return self._openai_compatible(prompt)#返回大模型回答
            except Exception as e:
                return f"真实 LLM 调用失败，回退 Mock。错误：{e}\n\nMock answer based on prompt preview: {prompt[:500]}"

        #如果你的提问里包含「检索上下文」这几个字
        if "检索上下文" in prompt:
            # 返回专属的模拟回答
            return (
                "这是 Mock LLM 的回答。系统已经完成检索上下文构造。"
                "接下来你可以配置 OPENAI_COMPATIBLE_BASE_URL 和 OPENAI_API_KEY 接入真实 LLM。"
            )

        # 第三步：普通提问 → 返回默认模拟回答
        return "Mock LLM response: 当前是占位模型，请配置真实 LLM。"




    #和前端（JS / axios）调用第三方 API的原理、流程、格式一模一样      代码：Python 后台用 requests 发请求
    #用原生网络请求（底层写法）使用 requests 原生发 HTTP 请求（自己手写网络调用）    之前用别人写好的SDK
    # 私有方法（只在类内部使用）：调用兼容 OpenAI 格式的大模型 API
    def _openai_compatible(self, prompt: str) -> str:
        # 1. 拼接完整的 API 请求地址（标准格式）
        url = OPENAI_COMPATIBLE_BASE_URL.rstrip("/") + "/chat/completions"

        # 2. 请求头：身份验证+数据格式
        headers = {"Authorization": f"Bearer {OPENAI_API_KEY}",# API密钥（登录凭证）
                   "Content-Type": "application/json"}# 数据格式：JSON

        # 3. 请求参数：告诉大模型要做什么
        payload = {
            "model": self.model,# 使用的模型（deepseek_v4_pro）
            "messages": [{"role": "user", "content": prompt}], # 用户输入的问题 用户提示词
            "temperature": 0.2,
        }

        # 4. 发送 POST 网络请求，调用大模型
        resp = requests.post(url, headers=headers, json=payload, timeout=120)

        # 5. 如果请求失败（404/500），直接抛出异常
        #抛出状态
        resp.raise_for_status()

        # 6. 把服务器返回的 JSON 数据转成 Python 字典
        data = resp.json()#.json()requests 库自带的方法，专门解析 JSON 格式的文本。底层自动调用了 json.loads()
        # loads带s = String（字符串）
        # load不带s = File（文件）


        # 7. 提取大模型的回答文本并返回
        return data["choices"][0]["message"]["content"]
