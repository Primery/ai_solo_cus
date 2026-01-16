#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
日志工具模块
提供统一的日志记录功能
"""

import logging
import os
from typing import Optional
from .config_manager import get_config, get_config_manager


def setup_logger(name: str = "ai_system", config_path: str = None) -> logging.Logger:
    """
    设置日志记录器

    Args:
        name: 日志记录器名称
        config_path: 配置文件路径

    Returns:
        日志记录器实例
    """
    # 如果指定了配置路径，使用配置管理器获取配置
    if config_path:
        config_manager = get_config_manager(config_path)
        log_config = config_manager.get_logging_config()
    else:
        # 使用全局get_config函数获取配置
        log_config = get_config("logging", {})

    level = log_config.get("level", "INFO")
    file_path = log_config.get("file_path", "logs/ai_system.log")
    console_output = log_config.get("console_output", True)

    # 创建日志记录器
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # 避免重复添加处理器
    if logger.handlers:
        return logger

    # 创建格式化器
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # 文件输出处理器
    if file_path:
        # 确保日志目录存在
        log_dir = os.path.dirname(file_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        file_handler = logging.FileHandler(file_path, encoding='utf-8')
        file_handler.setLevel(getattr(logging, level.upper(), logging.INFO))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    # 控制台输出处理器
    if console_output:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, level.upper(), logging.INFO))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger


# 全局日志记录器实例
_logger: Optional[logging.Logger] = None


def get_logger(name: str = "ai_system", config_path: str = None) -> logging.Logger:
    """
    获取日志记录器实例（单例模式）

    Args:
        name: 日志记录器名称
        config_path: 配置文件路径

    Returns:
        日志记录器实例
    """
    global _logger
    if _logger is None:
        _logger = setup_logger(name, config_path)
    return _logger