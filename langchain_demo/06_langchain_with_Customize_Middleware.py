import os
from typing import Callable
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse

from llm import DeepSeek, Ollama
from tools import check_order_status, process_return


llm_dp = DeepSeek()
llm_ol = Ollama()
tools = [check_order_status, process_return]

@dataclass
class Context:
    user_id: str
    user_tier: str = "free"# free, pro, enterprise
    request_count: int = 0


class TierBasedRoutingMiddleware(AgentMiddleware):
    """根据用户等级路由到不同的模型"""

    def __init__(self, llm_dp, llm_ol):
        super().__init__()
        # 存储模型实例
        self.llm_dp = llm_dp
        self.llm_ol = llm_ol
        # 定义不同等级使用的模型
        self.tier_models = {
            "free": self.llm_ol,
            "pro": self.llm_dp,
            "enterprise": self.llm_dp
        }

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        # 获取用户等级
        user_tier = request.runtime.context.user_tier

        # 动态选择模型
        model = self.tier_models.get(user_tier, self.llm_dp)
        # 使用推荐的 override 方法而不是直接赋值
        request = request.override(model=model)

        # 记录请求次数
        request.runtime.context.request_count += 1

        # 根据模型实例判断是DeepSeek还是Ollama
        model_name = "DeepSeek" if model is self.llm_dp else "Ollama"
        print(f"[中间件] 用户等级: {user_tier}, 使用模型: {model_name}")

        return handler(request)

service_agent = create_agent(
    model = llm_dp,
    tools = tools,
    system_prompt="""你是一个专业的客户服务助手。
    你可以帮助客户查询订单状态和处理退货申请。
    始终保持礼貌和专业的态度。""",
    middleware=[
        TierBasedRoutingMiddleware(llm_dp=llm_dp, llm_ol=llm_ol)
    ],
    context_schema=Context
)

# 模拟客户咨询
user_message = "请问我的订单ORD12345发货了吗？"
print(f"原始用户消息: {user_message}")


# response = service_agent.invoke(
#     {"messages": [{
#         "role": "user",
#         "content": user_message,
#     }]},
#     context=Context(user_id="user_001", user_tier="free")
# )

response = service_agent.invoke(
    {"messages": [{
        "role": "user",
        "content": user_message,
    }]},
    context=Context(user_id="user_007", user_tier="pro")
)

# 打印所有消息以查看PII处理效果
print("\n=== 处理后的消息 ===")
for i, msg in enumerate(response["messages"]):
    print(f"消息 {i} ({type(msg).__name__}): {msg.content}")

print("\n=== 最终响应 ===")
print(response["messages"][-1].content)

# 输出
"""
原始用户消息: 请问我的订单ORD12345发货了吗？
[中间件] 用户等级: pro, 使用模型: DeepSeek
[中间件] 用户等级: pro, 使用模型: DeepSeek

=== 处理后的消息 ===
消息 0 (HumanMessage): 请问我的订单ORD12345发货了吗？
消息 1 (AIMessage): 我来帮您查询订单ORD12345的状态。
消息 2 (ToolMessage): 订单ORD12345已发货，预计明天送达
消息 3 (AIMessage): 您好！根据查询结果，您的订单ORD12345已经发货了，预计明天就能送达。请您注意查收快递。如果您还有其他问题或需要进一步的帮助，请随时告诉我！

=== 最终响应 ===
您好！根据查询结果，您的订单ORD12345已经发货了，预计明天就能送达。请您注意查收快递。如果您还有其他问题或需要进一步的帮助，请随时告诉我！
"""