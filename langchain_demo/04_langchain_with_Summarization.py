"""
SummarizationMiddleware 测试示例
基于LangChain官方文档的正确配置方法

关键配置参数：
1. trigger: 触发摘要的条件，可以是("tokens", 阈值)或("messages", 数量)
2. keep: 摘要后保留的上下文，如("messages", 10)保留最近10条消息
3. model: 用于生成摘要的模型

官方文档参考：https://docs.langchain.com/oss/python/langchain/middleware/built-in
"""

import os
from typing import Dict, Any, List

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

from llm import DeepSeek, Ollama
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
        token_usage = response.llm_output.get('token_usage', {})
        if token_usage:
            print(f"[Middleware] LLM 处理完成。Token使用: {token_usage}")


llm = DeepSeek(callbacks=[LoggingHandler()])
tools = [check_order_status, process_return]


service_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""你是一个专业的客户服务助手。
    你可以帮助客户查询订单状态和处理退货申请。
    始终保持礼貌和专业的态度。""",
    middleware=[
        SummarizationMiddleware(
            model=llm,
            # 触发条件：当对话达到1000 tokens时自动生成摘要
            trigger=[
                ("tokens", 1000),
                # ("messages", 8)
            ],
            # 摘要后保留最近3条消息
            keep=("messages", 3),
            # 自定义摘要提示词 - 必须包含{messages}占位符
            summary_prompt="请将以下对话内容摘要为关键要点：\n\n{messages}\n\n摘要要求：保留订单号、问题和解决方案等重要信息。",
        )
    ]
)



# 测试SummarizationMiddleware
print("\n测试SummarizationMiddleware...")
print(f"阈值: 1000 tokens, 保留最近3条消息")

messages = []
summary_content = ""

# 简洁的用户消息
user_template = "请查询我的订单ORD12345{id}的状态、物流信息和预计送达时间。"

for i in range(10):
    user_msg = {"role": "user", "content": user_template.format(id=i+1)}
    messages.append(user_msg)
    
    print(f"\n轮次 {i+1}: {len(user_msg['content'])}字符")
    
    response = service_agent.invoke({"messages": messages})
    ai_response = response["messages"][-1]
    messages.append({"role": "assistant", "content": ai_response.content})
    
    # 检查摘要
    for msg in response["messages"]:
        if hasattr(msg, 'content') and ("摘要" in msg.content or "summary" in msg.content.lower() or "关键要点" in msg.content):
            summary_content += msg.content
            print(f"  发现摘要: {msg.content[:80]}...")
            break
    
    # 计算tokens
    estimated_tokens = sum(len(m["content"]) * 1.3 for m in messages)
    print(f"  累计tokens: {estimated_tokens:.0f}")

# 结果
print("\n" + "="*40)
print("测试结果:")
if summary_content:
    print("✅ SummarizationMiddleware 已触发")
    print(f"\n生成的摘要内容:")
    print("-" * 50)
    print(summary_content)
    print("-" * 50)
else:
    print("❌ SummarizationMiddleware 未触发")
    print(f"总tokens: {sum(len(m['content']) * 1.3 for m in messages):.0f}")

print(f"对话轮数: {len(messages)//2}")


# output:
"""
测试SummarizationMiddleware...
阈值: 1000 tokens, 保留最近3条消息

轮次 1: 32字符

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 370, 'prompt_tokens': 237, 'total_tokens': 607, 'completion_tokens_details': None, 'prompt_tokens_details': None}

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 183, 'prompt_tokens': 291, 'total_tokens': 474, 'completion_tokens_details': None, 'prompt_tokens_details': None}
  累计tokens: 150

轮次 2: 32字符

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 375, 'prompt_tokens': 314, 'total_tokens': 689, 'completion_tokens_details': None, 'prompt_tokens_details': None}

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 270, 'prompt_tokens': 368, 'total_tokens': 638, 'completion_tokens_details': None, 'prompt_tokens_details': None}
  累计tokens: 286

轮次 3: 32字符

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 397, 'prompt_tokens': 386, 'total_tokens': 783, 'completion_tokens_details': None, 'prompt_tokens_details': None}
  累计tokens: 422

轮次 4: 32字符

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 484, 'prompt_tokens': 458, 'total_tokens': 942, 'completion_tokens_details': None, 'prompt_tokens_details': None}

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 245, 'prompt_tokens': 512, 'total_tokens': 757, 'completion_tokens_details': None, 'prompt_tokens_details': None}
  累计tokens: 559

轮次 5: 32字符

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 408, 'prompt_tokens': 530, 'total_tokens': 938, 'completion_tokens_details': None, 'prompt_tokens_details': None}
  累计tokens: 696

轮次 6: 32字符

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 394, 'prompt_tokens': 602, 'total_tokens': 996, 'completion_tokens_details': None, 'prompt_tokens_details': None}

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 237, 'prompt_tokens': 656, 'total_tokens': 893, 'completion_tokens_details': None, 'prompt_tokens_details': None}
  累计tokens: 832

轮次 7: 32字符

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 452, 'prompt_tokens': 674, 'total_tokens': 1126, 'completion_tokens_details': None, 'prompt_tokens_details': None}

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 572, 'prompt_tokens': 458, 'total_tokens': 1030, 'completion_tokens_details': None, 'prompt_tokens_details': None}

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 263, 'prompt_tokens': 471, 'total_tokens': 734, 'completion_tokens_details': None, 'prompt_tokens_details': None}
  发现摘要: Here is a summary of the conversation to date:

**关键要点摘要：**  
1. **订单状态与送达时间**  ...
  累计tokens: 993

轮次 8: 32字符

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 378, 'prompt_tokens': 757, 'total_tokens': 1135, 'completion_tokens_details': None, 'prompt_tokens_details': None}
  累计tokens: 1154

轮次 9: 32字符

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 371, 'prompt_tokens': 840, 'total_tokens': 1211, 'completion_tokens_details': None, 'prompt_tokens_details': None}
  累计tokens: 1316

轮次 10: 33字符

[Middleware] LLM 开始处理请求...
[Middleware] LLM 处理完成。Token使用: {'completion_tokens': 351, 'prompt_tokens': 924, 'total_tokens': 1275, 'completion_tokens_details': None, 'prompt_tokens_details': None}
  累计tokens: 1479

========================================
测试结果:
✅ SummarizationMiddleware 已触发

生成的摘要内容:
--------------------------------------------------
Here is a summary of the conversation to date:

**关键要点摘要：**  
1. **订单状态与送达时间**  
   - 所有订单（ORD123451至ORD123456）均显示**已发货**，**预计明天送达**。  

2. **物流信息查询方式**  
   - **实时物流轨迹**：通过订单详情页查看。  
   - **人工咨询**：联系对应物流公司客服，提供订单号以获取具体运输进度。  

3. **重复性问题处理**  
   - 用户多次重复查询不同订单状态，AI均以统一回复格式提供解决方案，未出现差异性信息。  

4. **用户需求总结**  
   - 核心需求为确认订单状态、物流进度及预计送达时间，需明确订单号与标准化响应流程。
--------------------------------------------------
对话轮数: 10

"""