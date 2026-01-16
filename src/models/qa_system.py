#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
问答系统模块
提供完整的问答功能
"""

from typing import List, Dict, Any, Optional
from .vector_store import get_vector_store
from .data_processor import get_data_processor
from ..api.qwen_client import QwenClient


class QASystem:
    """问答系统核心类"""

    def __init__(self, config_path: str = None):
        """
        初始化问答系统

        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.vector_store = get_vector_store(config_path)
        self.data_processor = get_data_processor(config_path)
        self.qwen_client = QwenClient(config_path=config_path)
        self.logger = self._get_logger()

    def _get_logger(self):
        """获取日志记录器"""
        from ..utils.logger import get_logger
        return get_logger("qa_system")

    def add_documents(self, texts: List[str], metadata: List[Dict] = None) -> Dict[str, Any]:
        """
        添加文档到系统

        Args:
            texts: 文档文本列表
            metadata: 元数据列表（可选）

        Returns:
            操作结果
        """
        try:
            initial_count = self.vector_store.get_document_count()
            self.vector_store.add_documents(texts, metadata)
            final_count = self.vector_store.get_document_count()

            added_count = final_count - initial_count

            return {
                "status": "success",
                "message": f"成功添加 {added_count} 个文档",
                "added_count": added_count,
                "total_count": final_count
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"添加文档失败: {str(e)}",
                "error": str(e)
            }

    def load_data_files(self, file_paths: List[str]) -> Dict[str, Any]:
        """
        加载数据文件

        Args:
            file_paths: 文件路径列表

        Returns:
            操作结果
        """
        try:
            self.logger.info(f"加载 {len(file_paths)} 个数据文件")
            texts, metadata = self.data_processor.process_multiple_files(file_paths)

            if not texts:
                return {
                    "status": "warning",
                    "message": "没有找到有效数据"
                }

            # 验证数据
            cleaned_texts = self.data_processor.validate_data(texts)

            # 添加到向量数据库
            result = self.add_documents(cleaned_texts, metadata)
            return result
        except Exception as e:
            return {
                "status": "error",
                "message": f"加载数据文件失败: {str(e)}",
                "error": str(e)
            }

    def search_documents(self, query: str, top_k: int = None) -> List[Dict]:
        """
        搜索文档

        Args:
            query: 查询文本
            top_k: 返回的最相关文档数量

        Returns:
            包含文档和相似度的列表
        """
        try:
            return self.vector_store.search(query, top_k)
        except Exception as e:
            self.logger.error(f"搜索文档失败: {e}")
            return []

    def ask(self, question: str, model: str = None, top_k: int = None) -> Dict[str, Any]:
        """
        回答问题

        Args:
            question: 用户问题
            model: 模型名称
            top_k: 检索的文档数量

        Returns:
            包含答案和相关信息的字典
        """
        try:
            # 检索相关文档
            results = self.search_documents(question, top_k)

            # 构建上下文
            context = ""
            for i, result in enumerate(results, 1):
                context += f"\n参考文档{i}:\n{result['text']}\n"
                context += f"（相似度: {result['similarity']:.2f}）\n"

            # 获取提示词配置
            from ..utils.config_manager import get_config_manager
            config_manager = get_config_manager(self.config_path)
            prompt_config = config_manager.get_prompt_config()
            system_prompt = prompt_config.get("system_base", """你是一个专业的AI助手，擅长回答各种技术相关的问题。

你需要根据提供的上下文信息来回答用户的问题。如果上下文中没有相关信息，请诚实地告诉用户你不知道，不要编造信息。

上下文信息：
{context}

用户问题：{question}""")

            # 构建完整提示词
            prompt = system_prompt.format(
                context=context,
                question=question
            )

            # 调用千问生成回答
            response = self.qwen_client.generate_text_with_messages(
                messages=[
                    {
                        "role": "system",
                        "content": "你是一个专业的AI助手，擅长回答各种技术相关的问题。"
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                model=model
            )

            return {
                "question": question,
                "answer": response,
                "context": context,
                "sources": results,
                "model": model or self.qwen_client.default_model,
                "status": "success"
            }
        except Exception as e:
            self.logger.error(f"问答失败: {e}")
            return {
                "question": question,
                "error": str(e),
                "status": "error"
            }

    def save_vector_store(self, path: str = None) -> Dict[str, Any]:
        """
        保存向量数据库

        Args:
            path: 保存路径

        Returns:
            操作结果
        """
        try:
            self.vector_store.save(path)
            return {
                "status": "success",
                "message": f"向量数据库已保存到: {path or '默认路径'}"
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"保存向量数据库失败: {str(e)}",
                "error": str(e)
            }

    def load_vector_store(self, path: str = None) -> Dict[str, Any]:
        """
        加载向量数据库

        Args:
            path: 保存路径

        Returns:
            操作结果
        """
        try:
            self.vector_store.load(path)
            document_count = self.vector_store.get_document_count()
            return {
                "status": "success",
                "message": f"向量数据库已从 {path or '默认路径'} 加载，包含 {document_count} 个文档",
                "document_count": document_count
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"加载向量数据库失败: {str(e)}",
                "error": str(e)
            }

    def get_system_info(self) -> Dict[str, Any]:
        """
        获取系统信息

        Returns:
            系统信息
        """
        return {
            "document_count": self.vector_store.get_document_count(),
            "model_info": self.qwen_client.get_api_info(),
            "vector_info": self.vector_store.get_model_info(),
            "status": "ready" if self.vector_store.get_document_count() > 0 else "empty"
        }

    def clear_documents(self) -> Dict[str, Any]:
        """
        清空文档

        Returns:
            操作结果
        """
        try:
            self.vector_store.clear()
            return {
                "status": "success",
                "message": "文档已清空"
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"清空文档失败: {str(e)}",
                "error": str(e)
            }


def get_qa_system(config_path: str = None) -> QASystem:
    """
    获取问答系统实例

    Args:
        config_path: 配置文件路径

    Returns:
        问答系统实例
    """
    return QASystem(config_path)