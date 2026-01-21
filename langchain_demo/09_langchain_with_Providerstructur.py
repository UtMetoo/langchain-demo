from langchain.agents import create_agent
# ProviderStrategy 直接使用模型提供者内置的结构化输出能力，通过提供者的 API 强制模型返回符合指定模式的 JSON 响应
from langchain.agents.structured_output import ProviderStrategy
from pydantic import BaseModel

from llm import Ollama
from tools import web_search

llm = Ollama()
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
    response_format=ProviderStrategy(ProductComparison)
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
原始用户消息: 比较iPhone 17和华为 Mate80 各自的优缺点

=== 处理后的消息 ===
消息 0 (HumanMessage): 比较iPhone 17和华为 Mate80 各自的优缺点
消息 1 (AIMessage): {
  "product_name": "iPhone 17",
  "price": 999,
  "rating": 4.8,
  "pros": [
    "A18芯片性能强劲",
    "iOS系统流畅度和安全性",
    "生态系统无缝衔接",
    "MagSafe无线充电"
  ],
  "cons": [
    "电池续航仍需优化",
    "摄像头规格提升有限",
    "价格相对较高"
  ]
  ,
  "verdict": "iPhone 17在性能和系统体验上保持行业领先，适合追求稳定体验的用户"
}

=== 最终响应 ===
{
  "product_name": "iPhone 17",
  "price": 999,
  "rating": 4.8,
  "pros": [
    "A18芯片性能强劲",
    "iOS系统流畅度和安全性",
    "生态系统无缝衔接",
    "MagSafe无线充电"
  ],
  "cons": [
    "电池续航仍需优化",
    "摄像头规格提升有限",
    "价格相对较高"
  ]
  ,
  "verdict": "iPhone 17在性能和系统体验上保持行业领先，适合追求稳定体验的用户"
}

"""