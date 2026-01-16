# AI模型训练和问答系统

基于千问模型的智能问答平台，支持多种数据源的模型训练和问答功能。

## 功能特性

1. **多数据源支持**: 支持CSV、TXT、JSON等多种数据格式
2. **向量数据库**: 使用FAISS实现高效的相似度检索
3. **千问集成**: 集成阿里云千问大模型API
4. **Web界面**: 提供友好的Web交互界面
5. **RESTful API**: 提供完整的API接口
6. **模型管理**: 支持模型的保存、加载和管理

## 系统架构

```
ai_solo3/
├── config/                 # 配置文件
│   └── config.yaml        # 系统配置
├── data/                  # 数据目录
│   └── sample_data.csv    # 示例数据
├── models/                # 模型存储
│   └── vector_store/      # 向量数据库
├── src/                   # 源代码
│   ├── api/               # API客户端
│   │   └── qwen_client.py # 千问API客户端
│   ├── models/            # 核心模型
│   │   ├── data_processor.py # 数据处理
│   │   ├── qa_system.py   # 问答系统
│   │   └── vector_store.py # 向量存储
│   ├── utils/             # 工具模块
│   │   ├── config_manager.py # 配置管理
│   │   └── logger.py      # 日志工具
│   └── web/               # Web服务
│       └── app.py         # Flask应用
├── templates/             # 模板文件
│   └── index.html         # 主页面
├── static/                # 静态文件
├── logs/                  # 日志目录
├── requirements.txt       # 依赖文件
└── README.md             # 说明文档
```

## 安装部署

### 1. 环境要求

- Python 3.8+
- 千问API密钥（从阿里云百炼平台获取）

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置系统

编辑 `config/config.yaml` 文件，设置千问API密钥：

```yaml
api:
  dashscope_key: "your-api-key-here"  # 替换为你的实际API密钥
  default_model: "qwen-turbo"
```

### 4. 启动服务

```bash
python -m src.web.app
```

服务将在 `http://localhost:5000` 启动。

## 使用方法

### 1. Web界面使用

访问 `http://localhost:5000` 使用Web界面：

1. **数据管理**: 加载CSV、TXT、JSON等格式的数据文件
2. **模型保存/加载**: 保存训练好的模型或加载已有的模型
3. **智能问答**: 输入问题获取AI回答
4. **文档检索**: 根据关键词检索相关文档

### 2. API接口使用

系统提供以下RESTful API接口：

#### 获取系统信息
```bash
GET /api/v1/system/info
```

#### 加载数据文件
```bash
POST /api/v1/data/load
Content-Type: application/json

{
  "file_paths": ["data/sample_data.csv"]
}
```

#### 问答接口
```bash
POST /api/v1/ask
Content-Type: application/json

{
  "question": "什么是人工智能？",
  "model": "qwen-turbo",
  "top_k": 5
}
```

#### 文档检索
```bash
POST /api/v1/search
Content-Type: application/json

{
  "query": "机器学习",
  "top_k": 5
}
```

#### 保存向量数据库
```bash
POST /api/v1/vector/save
Content-Type: application/json

{
  "path": "models/vector_store"
}
```

#### 加载向量数据库
```bash
POST /api/v1/vector/load
Content-Type: application/json

{
  "path": "models/vector_store"
}
```

#### 清空文档
```bash
POST /api/v1/documents/clear
```

## 技术特点

### 1. 模块化设计
- 清晰的分层架构
- 高内聚低耦合
- 易于扩展和维护

### 2. 配置驱动
- 支持YAML配置文件
- 环境变量覆盖
- 默认值管理

### 3. 完整功能
- 检索增强生成(RAG)
- 向量数据库管理
- 多种接口支持

## 支持的数据格式

### CSV格式
支持问答对格式的CSV文件：
```csv
question,answer,category
什么是人工智能？,人工智能是...,基础知识
```

### TXT格式
支持纯文本文件，系统会自动分块处理。

### JSON格式
支持JSON格式的数据文件。

## 性能优化

1. **向量缓存**: 使用FAISS实现高效的向量检索
2. **文本分块**: 智能的文本分块和重叠策略
3. **API重试**: 自动重试机制确保API调用稳定性
4. **日志记录**: 完整的日志记录便于问题排查

## 安全特性

1. **输入验证**: 对用户输入进行验证和清理
2. **长度限制**: 限制输入文本的最大长度
3. **错误处理**: 完善的错误处理机制
4. **日志安全**: 敏感信息脱敏处理

## 扩展性

1. **插件化架构**: 易于添加新的数据源支持
2. **模型抽象**: 支持多种大语言模型
3. **接口扩展**: 可以轻松添加新的API接口
4. **配置灵活**: 通过配置文件控制系统行为

## 贡献指南

欢迎提交Issue和Pull Request来改进这个项目。

## 许可证

MIT License