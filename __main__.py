#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI模型训练和问答系统主入口
"""

import os
import sys

# 添加src目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.web.app import create_app

if __name__ == '__main__':
    # 创建应用实例
    app = create_app()

    # 启动Flask应用
    print("=" * 60)
    print("AI模型训练和问答系统正在启动...")
    print("Web界面: http://localhost:5000")
    print("=" * 60)

    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True
    )