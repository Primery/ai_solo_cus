#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据处理模块
支持多种数据源的加载和处理
"""

import os
import json
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
import yaml


class DataProcessor:
    """数据处理类"""

    def __init__(self, config_path: str = None):
        """
        初始化数据处理器

        Args:
            config_path: 配置文件路径
        """
        from ..utils.config_manager import get_config_manager
        self.config_manager = get_config_manager(config_path)
        self.data_config = self.config_manager.get_data_processing_config()
        self.logger = self._get_logger()

    def _get_logger(self):
        """获取日志记录器"""
        from ..utils.logger import get_logger
        return get_logger("data_processor")

    def load_data(self, file_path: str) -> Tuple[List[str], List[Dict]]:
        """
        加载数据文件

        Args:
            file_path: 文件路径

        Returns:
            (文本列表, 元数据列表)

        Raises:
            FileNotFoundError: 文件不存在
            ValueError: 不支持的文件格式
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        file_ext = file_path.split('.')[-1].lower()

        if file_ext == 'csv':
            return self._load_csv(file_path)
        elif file_ext == 'json':
            return self._load_json(file_path)
        elif file_ext == 'txt':
            return self._load_txt(file_path)
        elif file_ext == 'yaml' or file_ext == 'yml':
            return self._load_yaml(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {file_ext}")

    def _load_csv(self, file_path: str) -> Tuple[List[str], List[Dict]]:
        """加载CSV文件"""
        self.logger.info(f"加载CSV文件: {file_path}")
        df = pd.read_csv(file_path)

        texts = []
        metadata = []

        # 如果是问答对格式（question, answer, category）
        if 'question' in df.columns and 'answer' in df.columns:
            for _, row in df.iterrows():
                text = f"问题: {row['question']}\n答案: {row['answer']}"
                texts.append(text)
                meta = {
                    "question": row["question"],
                    "answer": row["answer"],
                    "category": row.get("category", ""),
                    "type": "qa"
                }
                metadata.append(meta)
        else:
            # 如果是普通CSV，将所有列合并为文本
            for _, row in df.iterrows():
                text = " | ".join([f"{col}: {val}" for col, val in row.items()])
                texts.append(text)
                metadata.append({"source": file_path, "type": "csv"})

        self.logger.info(f"成功加载CSV文件，共 {len(texts)} 条数据")
        return texts, metadata

    def _load_json(self, file_path: str) -> Tuple[List[str], List[Dict]]:
        """加载JSON文件"""
        self.logger.info(f"加载JSON文件: {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        texts = []
        metadata = []

        if isinstance(data, list):
            # 如果是列表，处理每个元素
            for i, item in enumerate(data):
                if isinstance(item, dict):
                    # 如果是字典，提取question/answer或text字段
                    if 'question' in item and 'answer' in item:
                        text = f"问题: {item['question']}\n答案: {item['answer']}"
                    elif 'text' in item:
                        text = item['text']
                    else:
                        text = json.dumps(item, ensure_ascii=False)
                    texts.append(text)
                    metadata.append({
                        "source": file_path,
                        "index": i,
                        "type": "json"
                    })
        elif isinstance(data, dict):
            # 如果是字典，转换为文本
            text = json.dumps(data, ensure_ascii=False)
            texts.append(text)
            metadata.append({"source": file_path, "type": "json"})

        self.logger.info(f"成功加载JSON文件，共 {len(texts)} 条数据")
        return texts, metadata

    def _load_txt(self, file_path: str) -> Tuple[List[str], List[Dict]]:
        """加载TXT文件"""
        self.logger.info(f"加载TXT文件: {file_path}")

        chunk_size = self.data_config.get("chunk_size", 500)
        chunk_overlap = self.data_config.get("chunk_overlap", 50)

        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # 分块处理
        chunks = self._chunk_text(content, chunk_size, chunk_overlap)
        texts = [chunk.strip() for chunk in chunks if chunk.strip()]
        metadata = [{"source": file_path, "chunk_index": i, "type": "txt"} for i in range(len(texts))]

        self.logger.info(f"成功加载TXT文件，共 {len(texts)} 块数据")
        return texts, metadata

    def _load_yaml(self, file_path: str) -> Tuple[List[str], List[Dict]]:
        """加载YAML文件"""
        self.logger.info(f"加载YAML文件: {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        texts = []
        metadata = []

        if isinstance(data, list):
            for i, item in enumerate(data):
                if isinstance(item, dict):
                    if 'question' in item and 'answer' in item:
                        text = f"问题: {item['question']}\n答案: {item['answer']}"
                    elif 'text' in item:
                        text = item['text']
                    else:
                        text = yaml.dump(item, allow_unicode=True)
                    texts.append(text)
                    metadata.append({
                        "source": file_path,
                        "index": i,
                        "type": "yaml"
                    })
        elif isinstance(data, dict):
            text = yaml.dump(data, allow_unicode=True)
            texts.append(text)
            metadata.append({"source": file_path, "type": "yaml"})

        self.logger.info(f"成功加载YAML文件，共 {len(texts)} 条数据")
        return texts, metadata

    def _chunk_text(self, text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        """
        分块文本

        Args:
            text: 文本内容
            chunk_size: 分块大小
            chunk_overlap: 重叠大小

        Returns:
            文本块列表
        """
        import jieba

        # 使用jieba进行中文分词
        words = jieba.lcut(text)

        chunks = []
        current_chunk = []
        current_length = 0

        for word in words:
            if current_length + len(word) > chunk_size and current_chunk:
                # 添加当前块
                chunks.append(''.join(current_chunk))

                # 重置当前块，保留重叠部分
                if chunk_overlap > 0:
                    # 计算需要保留的词数
                    overlap_words = []
                    overlap_length = 0
                    for w in reversed(current_chunk):
                        if overlap_length + len(w) <= chunk_overlap:
                            overlap_words.insert(0, w)
                            overlap_length += len(w)
                        else:
                            break
                    current_chunk = overlap_words
                    current_length = overlap_length
                else:
                    current_chunk = []
                    current_length = 0

            current_chunk.append(word)
            current_length += len(word)

        # 添加最后一个块
        if current_chunk:
            chunks.append(''.join(current_chunk))

        return chunks

    def process_multiple_files(self, file_paths: List[str]) -> Tuple[List[str], List[Dict]]:
        """
        处理多个文件

        Args:
            file_paths: 文件路径列表

        Returns:
            (所有文本列表, 所有元数据列表)
        """
        all_texts = []
        all_metadata = []

        for file_path in file_paths:
            try:
                texts, metadata = self.load_data(file_path)
                all_texts.extend(texts)
                all_metadata.extend(metadata)
            except Exception as e:
                self.logger.error(f"处理文件 {file_path} 时出错: {e}")

        self.logger.info(f"所有文件处理完成，共 {len(all_texts)} 条数据")
        return all_texts, all_metadata

    def validate_data(self, texts: List[str]) -> List[str]:
        """
        验证并清理数据

        Args:
            texts: 文本列表

        Returns:
            清理后的文本列表
        """
        cleaned_texts = []
        security_config = self.config_manager.get_security_config()
        max_length = security_config.get("max_input_length", 1000)

        for text in texts:
            # 去除空文本
            if not text or not text.strip():
                continue

            # 检查长度
            if len(text) > max_length:
                self.logger.warning(f"文本过长，将被截断: {len(text)} -> {max_length}")
                text = text[:max_length]

            cleaned_texts.append(text.strip())

        self.logger.info(f"数据验证完成，从 {len(texts)} 条清理为 {len(cleaned_texts)} 条")
        return cleaned_texts


def get_data_processor(config_path: str = None) -> DataProcessor:
    """
    获取数据处理器实例

    Args:
        config_path: 配置文件路径

    Returns:
        数据处理器实例
    """
    return DataProcessor(config_path)