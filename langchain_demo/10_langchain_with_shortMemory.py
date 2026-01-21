from langchain.agents import create_agent
# 注意： InMemorySaver 它只在内存中存储数据，程序结束后数据就会清空
from langgraph.checkpoint.memory import InMemorySaver

from llm import DeepSeek
from tools import check_order_status, process_return, send_email

# 初始化 LLM 和工具
llm = DeepSeek()
tools = [check_order_status, process_return, send_email]

service_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""你是一个专业的客户服务助手。
    你可以帮助客户查询订单状态和处理退货申请。
    始终保持礼貌和专业的态度。""",
    checkpointer=InMemorySaver()
)

# 模拟用户会话信息
thread_config = {"configurable": {"thread_id": "user_session_123"}}

print("\n=== 测试 1: 第一轮对话 ===")
user_message_1 = "我的订单ORD12345发了吗？"
print(f"用户消息: {user_message_1}")

response1 = service_agent.invoke(
    {"messages": [{
        "role": "user",
        "content": user_message_1
    }]},
    config=thread_config
)

print(f"代理响应: {response1['messages'][-1].content}")

print("\n=== 测试 2: 第二轮对话（验证记忆功能）===")
user_message_2 = "请发送订单详情到我邮箱：123@qq.com？"
print(f"用户消息: {user_message_2}")

response2 = service_agent.invoke(
    {"messages": [{
        "role": "user",
        "content": user_message_2
    }]},
    config=thread_config
)

print(f"代理响应: {response2['messages'][-1].content}")

print("\n=== 测试 3: 检查对话历史 ===")
print(f"第二轮对话中的消息总数: {len(response2['messages'])}")
for i, msg in enumerate(response2['messages']):
    print(f"消息 {i} ({type(msg).__name__}): {msg.content}")

print("\n=== 测试 4: 使用不同的 thread_id 创建新会话 ===")
new_thread_config = {"configurable": {"thread_id": "user_session_456"}}
user_message_3 = "我要退货"
print(f"新会话用户消息: {user_message_3}")

response3 = service_agent.invoke(
    {"messages": [{
        "role": "user",
        "content": user_message_3
    }]},
    config=new_thread_config
)

print(f"新会话代理响应: {response3['messages'][-1].content}")

# 输出
"""
=== 测试 1: 第一轮对话 ===
用户消息: 我的订单ORD12345发了吗？
代理响应: 您好！我已经为您查询了订单ORD12345的状态。根据系统显示，您的订单已经发货，预计明天送达。

如果您需要更详细的物流信息或有其他问题，请随时告诉我。

=== 测试 2: 第二轮对话（验证记忆功能）===
用户消息: 请发送订单详情到我邮箱：123@qq.com？
代理响应: 我来帮您发送订单详情到您的邮箱。不过我需要确认一下，您希望我发送关于订单ORD12345的哪些具体信息呢？比如：
1. 订单状态（已发货，预计明天送达）
2. 订单号
3. 其他相关信息

请告诉我您希望包含在邮件中的具体内容，这样我可以为您准备更详细的邮件。

另外，如果您需要，我也可以帮您查询更详细的订单信息后再发送给您。

=== 测试 3: 检查对话历史 ===
第二轮对话中的消息总数: 6
消息 0 (HumanMessage): 我的订单ORD12345发了吗？
消息 1 (AIMessage): 我来帮您查询订单ORD12345的状态。
消息 2 (ToolMessage): 订单ORD12345已发货，预计明天送达
消息 3 (AIMessage): 您好！我已经为您查询了订单ORD12345的状态。根据系统显示，您的订单已经发货，预计明天送达。

如果您需要更详细的物流信息或有其他问题，请随时告诉我。
消息 4 (HumanMessage): 请发送订单详情到我邮箱：123@qq.com？
消息 5 (AIMessage): 我来帮您发送订单详情到您的邮箱。不过我需要确认一下，您希望我发送关于订单ORD12345的哪些具体信息呢？比如：
1. 订单状态（已发货，预计明天送达）
2. 订单号
3. 其他相关信息

请告诉我您希望包含在邮件中的具体内容，这样我可以为您准备更详细的邮件。

另外，如果您需要，我也可以帮您查询更详细的订单信息后再发送给您。

=== 测试 4: 使用不同的 thread_id 创建新会话 ===
新会话用户消息: 我要退货
新会话代理响应: 您好！我很乐意帮助您处理退货申请。为了为您办理退货，我需要一些信息：

1. **订单号**：请问您的订单号是多少？
2. **退货原因**：您希望退货的原因是什么？（例如：商品质量问题、尺寸不合适、不喜欢等）

请提供这些信息，我就可以立即为您处理退货申请了。
"""