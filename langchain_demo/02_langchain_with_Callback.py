import os
from typing import Dict, Any, List

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain.agents import create_agent

from llm import DeepSeek
from tools import check_order_status, process_return


class LoggingHandler(BaseCallbackHandler):
    """
    一个简单的中间件/回调，用于记录 LLM 的交互过程
    """
    def on_llm_start(
        self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any
    ) -> None:
        """LLM 开始处理请求时的回调"""
        print("\n[Middleware] LLM 开始处理请求...")

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """LLM 处理完成时的回调"""
        print(f"\n[Middleware] LLM 处理完成。消耗 Token: {response.llm_output.get('token_usage', 'N/A')}")


llm = DeepSeek(callbacks=[LoggingHandler()])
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
        "content": "我的订单ORD12345发了吗？"
    }]
})
print(response["messages"][-1].content)


# 输出
"""
[Middleware] LLM 开始处理请求...

[Middleware] LLM 处理完成。消耗 Token: {'completion_tokens': 56, 'prompt_tokens': 387, 'total_tokens': 443, 'completion_tokens_details': None, 'prompt_tokens_details': {'audio_tokens': None, 'cached_tokens': 384}, 'prompt_cache_hit_tokens': 384, 'prompt_cache_miss_tokens': 3}

[Middleware] LLM 开始处理请求...

[Middleware] LLM 处理完成。消耗 Token: {'completion_tokens': 40, 'prompt_tokens': 470, 'total_tokens': 510, 'completion_tokens_details': None, 'prompt_tokens_details': {'audio_tokens': None, 'cached_tokens': 448}, 'prompt_cache_hit_tokens': 448, 'prompt_cache_miss_tokens': 22}
您好！根据查询结果，您的订单ORD12345已经发货了，预计明天就会送达。请您注意查收快递。如果您需要更详细的物流信息或有其他问题，请随时告诉我！
"""