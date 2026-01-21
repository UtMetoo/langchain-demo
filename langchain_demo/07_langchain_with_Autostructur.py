from langchain.agents import create_agent
# langchanin 格式化工具AutoStrategy，根据模型能力和支持情况，自动在 ToolStrategy 和 ProviderStrategy 之间选择
from langchain.agents.structured_output import AutoStrategy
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
    # 由llm 自动匹配事先定义好的产品参数类：ProductComparison
    response_format=AutoStrategy(ProductComparison)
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

# # 直接获得结构化对象
# comparison: ProductComparison = response["structured_response"]
# print(f"产品: {comparison.product_name}")
# print(f"价格: ${comparison.price}")
# print(f"评分: {comparison.rating}/5")
# print(f"优点: {', '.join(comparison.pros)}")
# print(f"缺点: {', '.join(comparison.cons)}")
# print(f"建议: {comparison.verdict}")

# 打印所有消息以查看效果
print("\n=== 处理后的消息 ===")
for i, msg in enumerate(response["messages"]):
    print(f"消息 {i} ({type(msg).__name__}): {msg.content}")

print("\n=== 最终响应 ===")
print(response["messages"][-1].content)

# 输出
"""
...省略web research 内容...

消息 7 (AIMessage): 
消息 8 (ToolMessage): Returning structured response: product_name='iPhone 17' price=5999.0 rating=8.5 pros=['A19芯片性能强劲，单核性能领先', 'iOS系统生态完善，与苹果设备无缝协同', '屏幕素质优秀，支持ProMotion 120Hz自适应刷新率', '视频拍摄能力强，支持4K 60fps杜比视界', '超瓷晶面板耐用性提升，抗刮划能力强', '机身轻薄，手感好'] cons=['无独立长焦镜头，远摄能力弱', '快充功率较低（40W），相比安卓旗舰落后', '电池容量较小，续航相对一般', '价格偏高，性价比不如安卓旗舰', '国行版AI功能受限', '散热表现一般'] verdict='iPhone 17是一款性能强劲、生态完善的旗舰手机，适合苹果生态用户和注重视频拍摄的用户。但在长焦摄影、快充续航等方面存在明显短板。'

=== 最终响应 ===
Returning structured response: product_name='iPhone 17' price=5999.0 rating=8.5 pros=['A19芯片性能强劲，单核性能领先', 'iOS系统生态完善，与苹果设备无缝协同', '屏幕素质优秀，支持ProMotion 120Hz自适应刷新率', '视频拍摄能力强，支持4K 60fps杜比视界', '超瓷晶面板耐用性提升，抗刮划能力强', '机身轻薄，手感好'] cons=['无独立长焦镜头，远摄能力弱', '快充功率较低（40W），相比安卓旗舰落后', '电池容量较小，续航相对一般', '价格偏高，性价比不如安卓旗舰', '国行版AI功能受限', '散热表现一般'] verdict='iPhone 17是一款性能强劲、生态完善的旗舰手机，适合苹果生态用户和注重视频拍摄的用户。但在长焦摄影、快充续航等方面存在明显短板。'
"""