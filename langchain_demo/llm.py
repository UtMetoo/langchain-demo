import os
from dotenv import load_dotenv

os.environ['HTTP_PROXY'] = ''

# 加载 .env 文件
load_dotenv()
from langchain_openai import ChatOpenAI

def DeepSeek(callbacks=None):
    return ChatOpenAI(
        model="deepseek-chat",
        api_key=os.environ.get("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
        temperature=0,
        callbacks=callbacks
    )

def Ollama(callbacks=None):
    return ChatOpenAI(
        model="qwen3:8b",
        api_key=os.environ.get("OLLAMA_API_KEY") or "ollama",  # Ollama不需要真正的API key，但需要非空值
        base_url="http://ollama.host:11434/v1",  # OpenAI兼容端点
        temperature=0,
        callbacks=callbacks
    )
