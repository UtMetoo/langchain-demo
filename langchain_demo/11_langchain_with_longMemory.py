import os
from dotenv import load_dotenv
import psycopg

from langchain.agents import create_agent
# 注意： 将对话内容存入数据库就变为了长期记忆，程序结束后记忆还在
from langgraph.checkpoint.postgres import PostgresSaver

from llm import DeepSeek
from tools import check_order_status, process_return, send_email

# 初始化 LLM 和工具
llm = DeepSeek()
tools = [check_order_status, process_return, send_email]

# 加载 .env 文件
load_dotenv()
# 配置PostgreSQL检查点
with PostgresSaver.from_conn_string(os.environ.get("POSTGRESQL_CONN")) as checkpointer:
    checkpointer.setup()  # 首次使用时需要调用setup()

    service_agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="""你是一个专业的客户服务助手。
        你可以帮助客户查询订单状态和处理退货申请。
        始终保持礼貌和专业的态度。""",
        checkpointer=checkpointer
    )

    # 模拟用户会话信息
    thread_config = {"configurable": {"thread_id": "user_session_123"}}

    print("\n=== 测试 1: 第一轮对话 ===")
    user_message_1 = "我的订单ORD54321发了吗？"
    print(f"用户消息: {user_message_1}")

    response1 = service_agent.invoke(
        {"messages": [{
            "role": "user",
            "content": user_message_1
        }]},
        config=thread_config
    )

    print(f"代理响应: {response1['messages'][-1].content}")

    # print("\n=== 测试 2: 第二轮对话（验证记忆功能）===")
    # user_message_2 = "请发送订单详情到我邮箱：123@qq.com？"
    # print(f"用户消息: {user_message_2}")

    # response2 = service_agent.invoke(
    #     {"messages": [{
    #         "role": "user",
    #         "content": user_message_2
    #     }]},
    #     config=thread_config
    # )

    # print(f"代理响应: {response2['messages'][-1].content}")

    # print("\n=== 测试 3: 检查对话历史 ===")
    # print(f"第二轮对话中的消息总数: {len(response2['messages'])}")
    # for i, msg in enumerate(response2['messages']):
    #     print(f"消息 {i} ({type(msg).__name__}): {msg.content}")



# 输出
"""
# 第一次执行会话：
python langchain_demo/langchain_with_longMemory.py 

=== 测试 1: 第一轮对话 ===
用户消息: 我的订单ORD12345发了吗？
代理响应: 您好！我已经为您查询了订单ORD12345的状态，并将详细信息发送到了您的邮箱 123@qq.com。

**订单状态总结：**
- 订单号：ORD12345
- 状态：已发货
- 预计送达时间：明天

您的订单已经成功发货，预计明天会送达您指定的地址。请保持电话畅通以便快递员联系您。

邮件已经成功发送，请您查收邮箱。如果您还需要其他帮助，请随时告诉我！


# 第二次执行会话：
python langchain_demo/langchain_with_longMemory.py 

=== 测试 2: 第二轮对话（验证记忆功能）===
用户消息: 请发送订单详情到我邮箱：123@qq.com？
代理响应: 您好！我看到您再次请求发送订单详情到邮箱 123@qq.com。

不过，我需要确认一下您想要查询的是哪个订单的详情。刚才我已经为您查询了订单ORD12345并发送了相关信息。

请问您是想：
1. 重新发送订单ORD12345的详情到您的邮箱？
2. 还是想查询其他订单的详情并发送到邮箱？

如果您想重新发送订单ORD12345的详情，我可以立即为您发送。如果您想查询其他订单，请提供订单号，我会为您查询并发送相关信息。

请告诉我您的具体需求，我很乐意为您提供帮助！

=== 测试 3: 检查对话历史 ===
第二轮对话中的消息总数: 10
消息 0 (HumanMessage): 请发送订单详情到我邮箱：123@qq.com？
消息 1 (AIMessage): 您好！我很乐意帮助您将订单详情发送到您的邮箱。不过，为了能够查询到您的订单信息并发送给您，我需要知道您的订单号。

请您提供一下订单号，这样我就可以：
1. 查询您的订单状态
2. 将详细的订单信息发送到您指定的邮箱 123@qq.com

请问您的订单号是多少呢？
消息 2 (HumanMessage): 我的订单ORD12345发了吗？
消息 3 (AIMessage): 我来帮您查询订单ORD12345的状态。
消息 4 (ToolMessage): 订单ORD12345已发货，预计明天送达
消息 5 (AIMessage): 好的，我已经查询到您的订单状态。现在我将订单详情发送到您的邮箱 123@qq.com。
消息 6 (ToolMessage): Email sent to 123@qq.com with subject '订单ORD12345详情'
消息 7 (AIMessage): 您好！我已经为您查询了订单ORD12345的状态，并将详细信息发送到了您的邮箱 123@qq.com。

**订单状态总结：**
- 订单号：ORD12345
- 状态：已发货
- 预计送达时间：明天

您的订单已经成功发货，预计明天会送达您指定的地址。请保持电话畅通以便快递员联系您。

邮件已经成功发送，请您查收邮箱。如果您还需要其他帮助，请随时告诉我！
消息 8 (HumanMessage): 请发送订单详情到我邮箱：123@qq.com？
消息 9 (AIMessage): 您好！我看到您再次请求发送订单详情到邮箱 123@qq.com。

不过，我需要确认一下您想要查询的是哪个订单的详情。刚才我已经为您查询了订单ORD12345并发送了相关信息。

请问您是想：
1. 重新发送订单ORD12345的详情到您的邮箱？
2. 还是想查询其他订单的详情并发送到邮箱？

如果您想重新发送订单ORD12345的详情，我可以立即为您发送。如果您想查询其他订单，请提供订单号，我会为您查询并发送相关信息。

请告诉我您的具体需求，我很乐意为您提供帮助！
"""