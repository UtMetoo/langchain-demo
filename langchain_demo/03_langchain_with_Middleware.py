import os
from typing import Dict, Any, List

from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware

from llm import DeepSeek
from tools import check_order_status, process_return


llm = DeepSeek()
tools = [check_order_status, process_return]

service_agent = create_agent(
    model = llm,
    tools = tools,
    system_prompt="""你是一个专业的客户服务助手。
    你可以帮助客户查询订单状态和处理退货申请。
    始终保持礼貌和专业的态度。""",
    middleware=[
        # 自动屏蔽邮箱地址 （ 被替换为[REDACTED_EMAIL]）
        PIIMiddleware("email", strategy="redact", apply_to_input=True),
        # 屏蔽电话号码（被替换为 ****xxxx）
        PIIMiddleware(
            "phone_number",
            # 更精确的中国手机号正则表达式：11位，以1开头，第二位是3-9
            detector=r"\b1[3-9]\d{9}\b",
            strategy="mask"
        ),
        # 屏蔽身份证号 (被替换为[REDACTED_ID_CARD])
        PIIMiddleware(
            "id_card",
            detector=r"\d{17}[\dXx]",
            strategy="redact"
        )
    ]
)

# 模拟客户咨询
user_message = "我的邮箱 1234567@qq.com, 手机 13800001234，身份证：310123199901011234，请问我的订单ORD12345发货了吗？"
print(f"原始用户消息: {user_message}")


response = service_agent.invoke({
    "messages": [{
        "role": "user",
        "content": user_message
    }]
})

# 打印所有消息以查看PII处理效果
print("\n=== 处理后的消息 ===")
for i, msg in enumerate(response["messages"]):
    print(f"消息 {i} ({type(msg).__name__}): {msg.content}")

print("\n=== 最终响应 ===")
print(response["messages"][-1].content)

# 输出
"""
原始用户消息: 我的邮箱 1234567@qq.com, 手机 13800001234，身份证：310123199901011234，请问我的订单ORD12345发货了吗？

=== 处理后的消息 ===
消息 0 (HumanMessage): 我的邮箱 [REDACTED_EMAIL], 手机 ****1234，身份证：[REDACTED_ID_CARD]，请问我的订单ORD12345发货了吗？
消息 1 (AIMessage): 您好！我注意到您提供了订单号ORD12345，我可以帮您查询这个订单的状态。

不过，为了保护您的个人信息安全，我建议您不要通过公开渠道分享您的邮箱、手机号和身份证号码。这些信息属于个人敏感信息，应该妥善保管。

现在，让我为您查询订单ORD12345的状态：
消息 2 (ToolMessage): 订单ORD12345已发货，预计明天送达
消息 3 (AIMessage): 太好了！根据查询结果，您的订单ORD12345已经发货了，预计明天就会送达。

请您注意查收快递，如果明天没有收到包裹，或者有任何其他问题，请随时联系我。我会很乐意为您提供帮助！

另外，再次提醒您注意保护个人信息安全，避免在公开场合分享敏感信息。

=== 最终响应 ===
太好了！根据查询结果，您的订单ORD12345已经发货了，预计明天就会送达。

请您注意查收快递，如果明天没有收到包裹，或者有任何其他问题，请随时联系我。我会很乐意为您提供帮助！

另外，再次提醒您注意保护个人信息安全，避免在公开场合分享敏感信息。
"""