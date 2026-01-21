from langchain.agents import create_agent
# ToolStrategy 通过创建一个虚拟工具，让模型通过调用该工具来返回符合指定模式（Pydantic 模型、dataclass、TypedDict 或 JSON Schema）的结构化响应
from langchain.agents.structured_output import ToolStrategy
from pydantic import BaseModel

from llm import DeepSeek
from tools import web_search

llm = DeepSeek()
tools = [web_search]


class ProductComparison(BaseModel):
    """产品比较结果"""
    product_name: str
    price: float
    rating: float
    pros: list[str]
    cons: list[str]
    verdict: str  # 购买建议

service_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="你是一个数码产品专家，可以通过自身知识库和外部网页搜索工具，回答提出的数码问题。",
    # 由llm 自动匹配工具输出格式
    response_format=ToolStrategy(ProductComparison)
)

# 模拟客户提问
user_message = "比较iPhone 17和华为 Mate80 各自的优缺点"
print(f"原始用户消息: {user_message}")


response = service_agent.invoke({
    "messages": [{
        "role": "user",
        "content": user_message
    }]
})


# 打印所有消息以查看效果
print("\n=== 处理后的消息 ===")
for i, msg in enumerate(response["messages"]):
    print(f"消息 {i} ({type(msg).__name__}): {msg.content}")

print("\n=== 最终响应 ===")
print(response["messages"][-1].content)

# 输出
"""
...省略web research 内容...

消息 10 (ToolMessage): Returning structured response: product_name='iPhone 17' price=799.0 rating=8.5 pros=['A19芯片性能强劲，功耗控制优秀', 'iOS 26系统流畅稳定，生态完善', '屏幕显示效果出色，支持120Hz ProMotion', '视频拍摄能力强，支持4K杜比视界', '机身轻薄，设计精致', 'Apple Intelligence AI功能强大', '环保材料使用率高'] cons=['续航相对保守，电池容量较小', '信号表现一般，弱网环境体验不佳', '充电速度较慢（40W有线/25W无线）', '相机表现相对保守，缺少专业功能', 'USB接口仅支持2.0速率', '价格较高', '应用生态相对封闭'] verdict='iPhone 17是一款性能强劲、系统流畅的旗舰手机，适合追求稳定体验、重视视频拍摄和苹果生态的用户。但续航和信号表现相对一般，充电速度也较慢。'

=== 最终响应 ===
Returning structured response: product_name='iPhone 17' price=799.0 rating=8.5 pros=['A19芯片性能强劲，功耗控制优秀', 'iOS 26系统流畅稳定，生态完善', '屏幕显示效果出色，支持120Hz ProMotion', '视频拍摄能力强，支持4K杜比视界', '机身轻薄，设计精致', 'Apple Intelligence AI功能强大', '环保材料使用率高'] cons=['续航相对保守，电池容量较小', '信号表现一般，弱网环境体验不佳', '充电速度较慢（40W有线/25W无线）', '相机表现相对保守，缺少专业功能', 'USB接口仅支持2.0速率', '价格较高', '应用生态相对封闭'] verdict='iPhone 17是一款性能强劲、系统流畅的旗舰手机，适合追求稳定体验、重视视频拍摄和苹果生态的用户。但续航和信号表现相对一般，充电速度也较慢。'
"""