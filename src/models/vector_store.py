#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
向量存储模块
提供向量数据库功能
"""

import os
import json
import faiss
import numpy as np
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer


class VectorStore:
    """向量存储类"""

    def __init__(self, config_path: str = None):
        """
        初始化向量存储

        Args:
            config_path: 配置文件路径
        """
        from ..utils.config_manager import get_config_manager
        self.config_manager = get_config_manager(config_path)
        self.vector_config = self.config_manager.get_vector_store_config()
        self.logger = self._get_logger()

        # 初始化嵌入模型
        embedding_model_name = self.vector_config.get("embedding_model", "paraphrase-multilingual-MiniLM-L12-v2")
        self.logger.info(f"加载嵌入模型: {embedding_model_name}")
        self.embedding_model = SentenceTransformer(embedding_model_name)

        # 向量数据库
        self.index = None
        self.documents = []
        self.metadata = []

    def _get_logger(self):
        """获取日志记录器"""
        from ..utils.logger import get_logger
        return get_logger("vector_store")

    def add_documents(self, texts: List[str], metadata: List[Dict] = None) -> None:
        """
        添加文档到向量数据库

        Args:
            texts: 文档文本列表
            metadata: 元数据列表（可选）
        """
        if metadata is None:
            metadata = [{}] * len(texts)

        # 生成嵌入向量
        self.logger.info(f"正在向量化 {len(texts)} 个文档...")
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        # 创建FAISS索引
        dimension = embeddings.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatL2(dimension)
            faiss.normalize_L2(embeddings)
            self.index.add(embeddings)
        else:
            faiss.normalize_L2(embeddings)
            self.index.add(embeddings)

        # 保存文档和元数据
        self.documents.extend(texts)
        self.metadata.extend(metadata)

        self.logger.info(f"已添加 {len(texts)} 个文档到向量数据库，总文档数: {len(self.documents)}")

    def search(self, query: str, top_k: int = None) -> List[Dict]:
        """
        搜索最相关的文档

        Args:
            query: 查询文本
            top_k: 返回的最相关文档数量

        Returns:
            包含文档和相似度的列表
        """
        if top_k is None:
            top_k = self.vector_config.get("default_top_k", 5)

        if self.index is None:
            raise ValueError("向量数据库为空，请先添加文档")

        # 向量化查询
        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)

        # 搜索
        distances, indices = self.index.search(query_embedding, min(top_k, len(self.documents)))

        # 构建结果
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.documents):
                results.append({
                    "text": self.documents[idx],
                    "metadata": self.metadata[idx] if idx < len(self.metadata) else {},
                    "similarity": float(1 / (1 + distance))  # 转换为相似度，并确保是Python原生float类型
                })

        return results[:top_k]

    def save(self, path: str = None) -> None:
        """
        保存向量数据库

        Args:
            path: 保存路径
        """
        if path is None:
            path = self.vector_config.get("storage_path", "models/vector_store")

        if self.index is None:
            raise ValueError("向量数据库为空")

        os.makedirs(path, exist_ok=True)

        # 保存FAISS索引
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))

        # 保存文档和元数据
        data = {
            "documents": self.documents,
            "metadata": self.metadata
        }

        with open(os.path.join(path, "data.json"), 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        self.logger.info(f"向量数据库已保存到: {path}")

    def load(self, path: str = None) -> None:
        """
        加载向量数据库

        Args:
            path: 保存路径
        """
        if path is None:
            path = self.vector_config.get("storage_path", "models/vector_store")

        # 加载FAISS索引
        self.index = faiss.read_index(os.path.join(path, "index.faiss"))

        # 加载文档和元数据
        with open(os.path.join(path, "data.json"), 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.documents = data["documents"]
        self.metadata = data["metadata"]

        self.logger.info(f"向量数据库已从 {path} 加载，包含 {len(self.documents)} 个文档")

    def get_document_count(self) -> int:
        """
        获取文档数量

        Returns:
            文档数量
        """
        return len(self.documents)

    def clear(self) -> None:
        """清空向量数据库"""
        self.index = None
        self.documents = []
        self.metadata = []

    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息

        Returns:
            模型信息
        """
        return {
            "embedding_model": self.vector_config.get("embedding_model", "paraphrase-multilingual-MiniLM-L12-v2"),
            "dimension": self.embedding_model.get_sentence_embedding_dimension() if self.embedding_model else 0,
            "document_count": len(self.documents)
        }


def get_vector_store(config_path: str = None) -> VectorStore:
    """
    获取向量存储实例

    Args:
        config_path: 配置文件路径

    Returns:
        向量存储实例
    """
    return VectorStore(config_path)