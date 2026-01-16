#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
千问API客户端模块
使用requests库直接调用千问官方API
"""

import os
import requests
from typing import Optional, Dict, Any, List
from ..utils.config_manager import get_config_manager

# 千问API配置
QWEN_API_BASE_URL = "https://dashscope.aliyuncs.com"
QWEN_API_TIMEOUT = 30


class QwenClient:
    """千问API客户端"""

    def __init__(self, api_key: str = None, config_path: str = None):
        """
        初始化API客户端

        Args:
            api_key: API密钥
            config_path: 配置文件路径
        """
        self.config_manager = get_config_manager(config_path)
        self.api_key = self._get_api_key(api_key)

        # 获取性能配置
        perf_config = self.config_manager.get_performance_config()
        self.timeout = perf_config.get("api_timeout", QWEN_API_TIMEOUT)
        self.max_retries = perf_config.get("max_retries", 3)

        # 获取默认模型
        api_config = self.config_manager.get_api_config()
        self.default_model = api_config.get("default_model", "qwen-turbo")

        # API基础URL
        self.base_url = QWEN_API_BASE_URL

        self.logger = self._get_logger()

    def _get_logger(self):
        """获取日志记录器"""
        from ..utils.logger import get_logger
        return get_logger("qwen_client")

    def _get_api_key(self, api_key: Optional[str]) -> Optional[str]:
        """
        获取API密钥

        Args:
            api_key: 直接提供的API密钥

        Returns:
            API密钥
        """
        # 优先使用参数提供的密钥
        if api_key:
            return api_key

        # 尝试从配置文件获取
        api_config = self.config_manager.get_api_config()
        config_key = api_config.get("dashscope_key", "")

        # 检查是否为空
        if config_key:
            return config_key

        # 回退到环境变量
        env_key = os.getenv("DASHSCOPE_API_KEY")
        return env_key

    def validate_api_key(self) -> bool:
        """
        验证API密钥是否有效

        Returns:
            是否有效
        """
        if not self.api_key:
            return False

        # 简单的格式验证
        if len(self.api_key) < 20 or not self.api_key.startswith("sk-"):
            self.logger.warning(f"API密钥格式可能不正确: {self.api_key[:10]}...")

        return True

    def _make_api_request(
        self,
        endpoint: str,
        data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        发送API请求

        Args:
            endpoint: API端点
            data: 请求数据

        Returns:
            API响应

        Raises:
            Exception: API调用失败
        """
        if not self.validate_api_key():
            raise ValueError("无效的API密钥")

        url = f"{self.base_url}{endpoint}"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    url,
                    headers=headers,
                    json=data,
                    timeout=self.timeout
                )

                response.raise_for_status()
                return response.json()

            except requests.exceptions.RequestException as e:
                error_msg = f"API调用异常 (尝试 {attempt + 1}/{self.max_retries}): {str(e)}"
                if attempt == self.max_retries - 1:
                    raise Exception(error_msg)
                self.logger.warning(error_msg)

        raise Exception("API调用失败，已达到最大重试次数")

    def generate_text(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        生成文本

        Args:
            prompt: 提示词
            model: 模型名称
            temperature: 温度参数
            max_tokens: 最大token数
            **kwargs: 其他参数

        Returns:
            生成的文本

        Raises:
            Exception: API调用失败
        """
        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]

        return self.generate_text_with_messages(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )

    def generate_text_with_messages(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        使用消息格式生成文本

        Args:
            messages: 消息列表
            model: 模型名称
            temperature: 温度参数
            max_tokens: 最大token数
            **kwargs: 其他参数

        Returns:
            生成的文本
        """
        if not self.validate_api_key():
            raise ValueError("无效的API密钥")

        model = model or self.default_model

        # 构建请求数据
        data = {
            "model": model,
            "messages": messages
        }

        # 添加可选参数
        if temperature is not None:
            data["temperature"] = temperature

        if max_tokens is not None:
            data["max_tokens"] = max_tokens

        # 添加其他参数
        data.update(kwargs)

        try:
            # 调用千问API
            response = self._make_api_request(
                endpoint="/compatible-mode/v1/chat/completions",
                data=data
            )

            # 解析响应
            if "choices" in response and len(response["choices"]) > 0:
                content = response["choices"][0].get("message", {}).get("content", "")
                if content:
                    return content
                else:
                    raise Exception("API响应中缺少内容")
            else:
                raise Exception(f"API响应格式错误: {response}")

        except Exception as e:
            raise Exception(f"调用千问API时出错: {str(e)}")

    def chat(
        self,
        user_message: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        对话接口

        Args:
            user_message: 用户消息
            system_prompt: 系统提示词
            model: 模型名称
            **kwargs: 其他参数

        Returns:
            AI回复
        """
        messages = []

        # 添加系统提示词
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })

        # 添加用户消息
        messages.append({
            "role": "user",
            "content": user_message
        })

        return self.generate_text_with_messages(messages, model, **kwargs)

    def get_available_models(self) -> List[str]:
        """
        获取支持的模型列表

        Returns:
            支持的模型名称列表
        """
        api_config = self.config_manager.get_api_config()
        return api_config.get("supported_models", [
            "qwen-turbo",
            "qwen-plus",
            "qwen-max",
            "qwen-max-longcontext",
            "qwen3-coder-plus",
            "qwen3-coder-turbo"
        ])

    def get_api_info(self) -> Dict[str, Any]:
        """
        获取API配置信息

        Returns:
            API配置信息
        """
        return {
            "api_key": self.api_key[:10] + "..." if self.api_key else None,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "default_model": self.default_model,
            "available_models": self.get_available_models()
        }