import os

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from llm import DeepSeek
from tools import check_order_status, process_return, send_email


llm = DeepSeek()
tools = [check_order_status, process_return, send_email]

service_agent = create_agent(
    model = llm,
    tools = tools,
    # Human actions requires a checkpointer to maintain state across interruptions.
    checkpointer=InMemorySaver(),
    system_prompt="""你是一个专业的客户服务助手。
    你可以帮助客户查询订单状态和处理退货申请。
    始终保持礼貌和专业的态度。
    
    当客户明确要求退货时，你应该：
    1. 先查询订单状态（使用check_order_status工具）
    2. 如果订单状态允许退货，直接调用process_return工具处理退货申请
    3. 如果客户要求发送邮件，直接调用send_email工具发送邮件
    
    注意：process_return和send_email工具需要人工审批，系统会自动中断等待批准。
    不要询问客户是否要立即申请退货，直接执行操作，系统会处理中断流程。""",
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "process_return": {
                    "allowed_decisions": ["approve", "edit", "reject"],
                    "require_reason": True# 拒绝时必须提供原因
                },
                "send_email": {
                    "allowed_decisions": ["approve", "reject"]
                }
            }
        )
    ]
)

# 模拟客户咨询
user_message = "请将订单ORD12345 退货，产品不满意。并将详细信息发送到我邮箱：12345@qq.com"

print(f"原始用户消息: {user_message}")

thread_config = {"configurable": {"thread_id": "12345"}}

# 首次调用agent
response = service_agent.invoke(
    {"messages": [{"role": "user", "content": user_message}]},
    config=thread_config
)

# 使用循环处理可能的多重中断
while True:
    if "__interrupt__" in response:
        # 程序暂停，等待人工决策
        print("\n=== 检测到中断，需要人工审批 ===")
        interrupt_data = response.get("__interrupt__", [])
        
        # 处理中断数据（可能是列表或字典）
        if isinstance(interrupt_data, list) and len(interrupt_data) > 0:
            # 取第一个中断
            first_interrupt = interrupt_data[-1]
            if isinstance(first_interrupt, dict):
                tool_name = first_interrupt.get('tool_name', '未知工具')
                args = first_interrupt.get('args', {})
            else:
                tool_name = str(first_interrupt)
                args = {}
        elif isinstance(interrupt_data, dict):
            tool_name = interrupt_data.get('tool_name', '未知工具')
            args = interrupt_data.get('args', {})
        else:
            tool_name = '未知工具'
            args = {}
        
        print(f"中断类型: {tool_name}")
        print(f"中断参数: {args}")
        
        decision = input("请审批操作 (approve/reject): ")

        if decision == "approve":
            # 继续执行
            print("批准操作，继续执行...")
            response = service_agent.invoke(
                Command(resume={"decisions": [{"type": "approve"}]}),
                config=thread_config
            )
        else:
            # 拒绝执行
            print("拒绝操作，取消执行...")
            response = service_agent.invoke(
                Command(resume={"decisions": [{"type": "reject","message": "用户取消操作"}]}),
                config=thread_config
            )
    else:
        # 没有中断，退出循环
        break

# 打印所有消息以查看AI、Tools中内容
print("\n=== 处理后的消息 ===")
for i, msg in enumerate(response["messages"]):
    print(f"消息 {i} ({type(msg).__name__}): {msg.content}")

print("\n=== 最终响应 ===")
print(response["messages"][-1].content)

# 输出
"""
原始用户消息: 请将订单ORD12345 退货，产品不满意。并将详细信息发送到我邮箱：12345@qq.com

=== 检测到中断，需要人工审批 ===
中断类型: Interrupt(value={'action_requests': [{'name': 'process_return', 'args': {'order_id': 'ORD12345', 'reason': '产品不满意'}, 'description': "Tool execution requires approval\n\nTool: process_return\nArgs: {'order_id': 'ORD12345', 'reason': '产品不满意'}"}], 'review_configs': [{'action_name': 'process_return', 'allowed_decisions': ['approve', 'edit', 'reject']}]}, id='be3e5fb17d621b446bb05320331b125e')
中断参数: {}
请审批操作 (approve/reject): approve
批准操作，继续执行...

=== 检测到中断，需要人工审批 ===
中断类型: Interrupt(value={'action_requests': [{'name': 'send_email', 'args': {'recipient': '12345@qq.com', 'subject': '订单ORD12345退货申请确认', 'body': '尊敬的客户，\n\n您的订单ORD12345退货申请已成功受理。\n\n退货详情：\n- 订单号：ORD12345\n- 退货原因：产品不满意\n- 订单状态：已发货，预计明天送达\n\n退货流程：\n1. 请等待快递员联系您安排取件\n2. 请确保产品包装完好，配件齐全\n3. 退货审核通过后，退款将在7-14个工作日内退回原支付账户\n\n如有任何问题，请随时联系我们。\n\n感谢您的支持！\n\n客户服务团队'}, 'description': "Tool execution requires approval\n\nTool: send_email\nArgs: {'recipient': '12345@qq.com', 'subject': '订单ORD12345退货申请确认', 'body': '尊敬的客户，\\n\\n您的订单ORD12345退货申请已成功受理。\\n\\n退货详情：\\n- 订单号：ORD12345\\n- 退货原因：产品不满意\\n- 订单状态：已发货，预计明天送达\\n\\n退货流程：\\n1. 请等待快递员联系您安排取件\\n2. 请确保产品包装完好，配件齐全\\n3. 退货审核通过后，退款将在7-14个工作日内退回原支付账户\\n\\n如有任何问题，请随时联系我们。\\n\\n感谢您的支持！\\n\\n客户服务团队'}"}], 'review_configs': [{'action_name': 'send_email', 'allowed_decisions': ['approve', 'reject']}]}, id='1ebe8e190898fb12878de72e2ed5d070')
中断参数: {}
请审批操作 (approve/reject): reject
拒绝操作，取消执行...

=== 处理后的消息 ===
消息 0 (HumanMessage): 请将订单ORD12345 退货，产品不满意。并将详细信息发送到我邮箱：12345@qq.com
消息 1 (AIMessage): 我来帮您处理订单ORD12345的退货申请。首先让我查询一下订单状态。
消息 2 (ToolMessage): 订单ORD12345已发货，预计明天送达
消息 3 (AIMessage): 订单ORD12345已发货，预计明天送达。现在我将为您处理退货申请。
消息 4 (ToolMessage): 订单ORD12345的退货申请已受理，原因是：产品不满意
消息 5 (AIMessage): 退货申请已受理。现在我将为您发送邮件到12345@qq.com，包含退货申请的详细信息。
消息 6 (ToolMessage): 用户取消操作
消息 7 (AIMessage): 邮件发送操作已被取消。不过您的退货申请已经成功受理。

我已经为您完成了以下操作：
1. 查询了订单ORD12345的状态 - 订单已发货，预计明天送达
2. 处理了退货申请 - 原因：产品不满意
3. 退货申请已成功受理

退货流程已启动，请等待快递员联系您安排取件。请确保产品包装完好，配件齐全。退货审核通过后，退款将在7-14个工作日内退回原支付账户。

如果您还需要其他帮助，请随时告诉我。

=== 最终响应 ===
邮件发送操作已被取消。不过您的退货申请已经成功受理。

我已经为您完成了以下操作：
1. 查询了订单ORD12345的状态 - 订单已发货，预计明天送达
2. 处理了退货申请 - 原因：产品不满意
3. 退货申请已成功受理

退货流程已启动，请等待快递员联系您安排取件。请确保产品包装完好，配件齐全。退货审核通过后，退款将在7-14个工作日内退回原支付账户。

如果您还需要其他帮助，请随时告诉我。
"""