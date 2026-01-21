import os
from tavily import TavilyClient
from dotenv import load_dotenv
from langchain.tools import tool

# 加载 .env 文件
load_dotenv()

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def check_order_status(order_id: str) -> str:
    """查询订单状态"""
    # 实际应用中这里会调用数据库或API
    return f"订单{order_id}已发货，预计明天送达"
@tool
def process_return(order_id: str, reason: str) -> str:
    """处理退货申请"""
    return f"订单{order_id}的退货申请已受理，原因是：{reason}"

@tool
def send_email(recipient: str, subject: str, body: str) -> str:
    """给指定邮箱发送邮件"""
    return f"Email sent to {recipient} with subject '{subject}'"


@tool
def web_search(query: str) -> str:
    """
    使用 Tavily 进行网络搜索并返回搜索结果。
    
    参数:
        query (str): 搜索查询字符串
        
    返回:
        str: 搜索结果的字符串表示
    """
    try:
        response = tavily_client.search(query, search_depth="advanced", max_results=5)
        results = response.get("results", [])
        
        if not results:
            return "未找到相关搜索结果。"
        
        # 格式化搜索结果
        formatted_results = []
        for result in results:
            title = result.get("title", "无标题")
            url = result.get("url", "")
            content = result.get("content", "")
            formatted_results.append(f"标题: {title}\n链接: {url}\n内容: {content}\n")
        
        return "\n".join(formatted_results)
    except Exception as e:
        return f"搜索过程中发生错误: {str(e)}"

tools = [check_order_status, process_return, send_email, web_search]