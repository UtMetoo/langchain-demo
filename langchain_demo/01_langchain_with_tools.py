from langchain.agents import create_agent

from llm import DeepSeek
from tools import check_order_status, process_return

llm = DeepSeek()
tools = [check_order_status, process_return]


service_agent = create_agent(
    model = llm,
    tools = tools,
    system_prompt="""你是一个专业的客户服务助手。
    你可以帮助客户查询订单状态和处理退货申请。
    始终保持礼貌和专业的态度。"""
)

# 模拟客户咨询
response = service_agent.invoke({
    "messages": [{
        "role": "user",
        # "content": "我的订单ORD12345发了吗？"
        "content": "我要退货！"
    }]
})
print(response["messages"][-1].content)


# 输出结果
"""
您好！我理解您想要退货。为了帮您处理退货申请，我需要一些信息：

1. **订单号**：请问您的订单号是多少？
2. **退货原因**：您能告诉我退货的原因吗？

请提供这些信息，我就可以立即为您处理退货申请了。
"""