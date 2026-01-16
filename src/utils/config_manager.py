#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置管理模块
读取和管理AI系统的配置
"""

import os
import yaml
from typing import Dict, Any, Optional


class ConfigManager:
    """配置管理器"""

    def __init__(self, config_path: str = None):
        """
        初始化配置管理器

        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path or "config/config.yaml"
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """
        加载配置文件

        Returns:
            配置字典
        """
        # 首先尝试加载实际配置文件
        config_file = self.config_path

        # 如果实际配置文件不存在，使用默认配置
        if not os.path.exists(config_file):
            return self._get_default_config()

        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                return config or self._get_default_config()
        except Exception as e:
            print(f"警告: 无法加载配置文件 {config_file}: {e}")
            return self._get_default_config()

    def _get_default_config(self) -> Dict[str, Any]:
        """
        获取默认配置

        Returns:
            默认配置字典
        """
        return {
            "api": {
                "dashscope_key": os.getenv("DASHSCOPE_API_KEY", ""),
                "default_model": "qwen-turbo",
                "supported_models": ["qwen-turbo", "qwen-plus", "qwen-max"]
            },
            "vector_store": {
                "embedding_model": "paraphrase-multilingual-MiniLM-L12-v2",
                "storage_path": "models/vector_store",
                "default_top_k": 5
            },
            "data_processing": {
                "chunk_size": 500,
                "chunk_overlap": 50,
                "supported_formats": ["csv", "txt", "json"]
            },
            "prompts": {
                "system_base": """你是一个专业的AI助手，擅长回答各种技术相关的问题。

你需要根据提供的上下文信息来回答用户的问题。如果上下文中没有相关信息，请诚实地告诉用户你不知道，不要编造信息。

上下文信息：
{context}

用户问题：{question}""",
                "error_handling": "系统遇到了一些问题，请稍后重试或联系管理员。"
            },
            "logging": {
                "level": "INFO",
                "file_path": "logs/ai_system.log",
                "console_output": True
            },
            "performance": {
                "api_timeout": 30,
                "max_retries": 3,
                "cache_enabled": True,
                "cache_ttl": 3600
            },
            "security": {
                "input_validation": True,
                "max_input_length": 1000,
                "sensitive_words": []
            }
        }

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        获取配置值

        Args:
            key_path: 配置键路径，使用点号分隔（如 "api.default_model"）
            default: 默认值

        Returns:
            配置值
        """
        keys = key_path.split('.')
        value = self.config

        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default

    def get_api_config(self) -> Dict[str, Any]:
        """获取API配置"""
        return self.config.get("api", {})

    def get_vector_store_config(self) -> Dict[str, Any]:
        """获取向量数据库配置"""
        return self.config.get("vector_store", {})

    def get_data_processing_config(self) -> Dict[str, Any]:
        """获取数据处理配置"""
        return self.config.get("data_processing", {})

    def get_prompt_config(self) -> Dict[str, Any]:
        """获取提示词配置"""
        return self.config.get("prompts", {})

    def get_logging_config(self) -> Dict[str, Any]:
        """获取日志配置"""
        return self.config.get("logging", {})

    def get_performance_config(self) -> Dict[str, Any]:
        """获取性能配置"""
        return self.config.get("performance", {})

    def get_security_config(self) -> Dict[str, Any]:
        """获取安全配置"""
        return self.config.get("security", {})


# 全局配置管理器实例
_config_manager: Optional[ConfigManager] = None


def get_config_manager(config_path: str = None) -> ConfigManager:
    """
    获取配置管理器实例（单例模式）

    Args:
        config_path: 配置文件路径

    Returns:
        配置管理器实例
    """
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager(config_path)
    return _config_manager


def get_config(key_path: str, default: Any = None) -> Any:
    """
    获取配置值的便捷函数

    Args:
        key_path: 配置键路径
        default: 默认值

    Returns:
        配置值
    """
    return get_config_manager().get(key_path, default)