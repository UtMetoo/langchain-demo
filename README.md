# LangChain 演示项目

这是一个基于 LangChain 和 LangGraph 的智能代理（Agent）演示项目，展示了如何使用 LangChain 构建功能丰富的 AI 代理系统。

**参考**: [为什么复杂AI项目要用LangChain？](https://mp.weixin.qq.com/s/CJAC5ETbIboL5HdlUl9G0g)



## 项目概述

本项目包含多个示例，逐步展示了 LangChain 的核心功能，从基础的代理构建到高级的记忆管理、中间件集成等。项目使用 DeepSeek 和 Ollama 作为 LLM 提供商，并集成了多种工具和功能。

### 主要特性

- **多 LLM 支持**: 支持 DeepSeek 和 Ollama 两种 LLM 提供商
- **工具集成**: 包含订单查询、退货处理、邮件发送、网络搜索等多种工具
- **中间件系统**: 演示了回调、PII 保护、自定义中间件等功能
- **记忆管理**: 包含短期记忆和基于 PostgreSQL 的长期记忆
- **结构化输出**: 支持自动结构化和工具结构化
- **人机交互**: 支持人类在环（Human-in-the-loop）的工作流

## 项目结构

```
langchain_demo/
├── llm.py                    # LLM 配置（DeepSeek 和 Ollama）
├── tools.py                  # 工具定义（订单、邮件、搜索等）
├── 01_langchain_with_tools.py           # 基础代理与工具
├── 02_langchain_with_Callback.py        # 回调中间件
├── 03_langchain_with_Middleware.py      # PII 保护中间件
├── 04_langchain_with_Summarization.py   # 摘要功能
├── 05_langchain_with_Humaninloop.py     # 人机交互
├── 06_langchain_with_Customize_Middleware.py  # 自定义中间件
├── 07_langchain_with_Autostructur.py    # 自动结构化
├── 08_langchain_with_Toolstructur.py    # 工具结构化
├── 09_langchain_with_Providerstructur.py # 提供商结构化
├── 10_langchain_with_shortMemory.py     # 短期记忆
├── 11_langchain_with_longMemory.py      # 长期记忆（PostgreSQL）
├── 11_docker-compose.yml                # PostgreSQL Docker 配置
├── 11_init-db.sh                        # 数据库初始化脚本
└── README.md                            # 本文档
```

## 环境配置

### 1. 安装依赖

```bash
pip install -r ../requirements.txt
```

### 2. 配置环境变量

创建或编辑 `.env` 文件（位于 `langgraph_demo/` 目录）：

```env
# DeepSeek API 密钥
DEEPSEEK_API_KEY="your_deepseek_api_key"

# Tavily 搜索 API 密钥
TAVILY_API_KEY="your_tavily_api_key"

# PostgreSQL 连接字符串（用于长期记忆）
POSTGRESQL_CONN="postgresql://username:password@host:5432/database"

# Ollama 配置（可选）
OLLAMA_API_KEY="ollama"  # Ollama 不需要真正的 API key
```

### 3. 数据库设置（可选，用于长期记忆）

如果需要使用长期记忆功能，需要运行 PostgreSQL 数据库：

```bash
# 使用 Docker Compose 启动 PostgreSQL
docker-compose -f 11_docker-compose.yml up -d

# 初始化数据库
bash 11_init-db.sh
```

## 使用示例

### 示例 1：基础代理与工具

运行基础代理示例：

```bash
python 01_langchain_with_tools.py
```

此示例展示了如何创建一个简单的客户服务代理，可以查询订单状态和处理退货申请。

### 示例 2：回调中间件

```bash
python 02_langchain_with_Callback.py
```

演示如何添加回调处理器来监控 LLM 的交互过程，记录 Token 使用情况。

### 示例 3：PII 保护中间件

```bash
python 03_langchain_with_Middleware.py
```

展示如何使用 PII（个人身份信息）中间件自动屏蔽敏感信息，如邮箱、电话号码和身份证号。

### 示例 4：长期记忆

```bash
python 11_langchain_with_longMemory.py
```

演示如何使用 PostgreSQL 作为检查点存储，实现跨会话的长期记忆功能。

## 工具说明

### 可用工具

1. **`check_order_status(order_id: str)`** - 查询订单状态
2. **`process_return(order_id: str, reason: str)`** - 处理退货申请
3. **`send_email(recipient: str, subject: str, body: str)`** - 发送邮件
4. **`web_search(query: str)`** - 使用 Tavily 进行网络搜索

### 自定义工具

您可以在 `tools.py` 中添加自定义工具。使用 `@tool` 装饰器定义新工具：

```python
from langchain.tools import tool

@tool
def your_custom_tool(param: str) -> str:
    """工具描述"""
    # 工具实现
    return "结果"
```

## LLM 配置

项目支持两种 LLM 提供商：

### 1. DeepSeek

默认使用 DeepSeek Chat 模型，需要配置 `DEEPSEEK_API_KEY`。

### 2. Ollama

支持本地运行的 Ollama，需要配置 `OLLAMA_API_KEY`（可设为 "ollama"）和正确的 `base_url`。

## 高级功能

### 记忆系统

- **短期记忆**: 使用内存存储，适用于单次会话
- **长期记忆**: 使用 PostgreSQL 存储，支持跨会话记忆

### 中间件系统

- **PII 保护**: 自动检测和屏蔽敏感信息
- **自定义中间件**: 可扩展的中间件架构
- **回调系统**: 监控和记录代理行为

### 结构化输出

- **自动结构化**: 自动解析 LLM 输出为结构化数据
- **工具结构化**: 定义工具的输出结构
- **提供商结构化**: 适配不同 LLM 提供商的结构化输出

## 故障排除

### 常见问题

1. **API 密钥错误**
   - 确保 `.env` 文件中的 API 密钥正确
   - 检查环境变量是否已加载

2. **PostgreSQL 连接失败**
   - 确保 PostgreSQL 服务正在运行
   - 检查连接字符串格式
   - 运行 `bash 11_init-db.sh` 初始化数据库

3. **导入错误**
   - 确保已安装所有依赖：`pip install -r ../requirements.txt`
   - 检查 Python 版本（建议 Python 3.10+）

### 调试建议

- 查看示例文件中的注释和输出示例
- 使用 `test_inmemorysaver.py` 测试内存存储功能
- 逐步运行示例，从简单到复杂

## 扩展开发

### 添加新工具

1. 在 `tools.py` 中定义新工具
2. 在相应的示例中导入和使用新工具
3. 更新代理的系统提示以支持新功能

### 集成新 LLM 提供商

1. 在 `llm.py` 中添加新的 LLM 配置函数
2. 更新示例中的 LLM 调用
3. 测试新提供商的兼容性

### 自定义工作流

1. 参考现有示例创建新的工作流
2. 结合不同的中间件和工具
3. 测试工作流的性能和准确性

## 许可证

本项目基于 MIT 许可证开源。

## 贡献

欢迎提交 Issue 和 Pull Request 来改进本项目。

## 相关资源

- [LangChain 官方文档](https://python.langchain.com/)
- [LangGraph 文档](https://langchain-ai.github.io/langgraph/)
- [DeepSeek API 文档](https://platform.deepseek.com/api-docs/)
- [Ollama 文档](https://ollama.com/)