#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Web应用主文件
提供Flask Web服务
"""

from flask import Flask, request, jsonify, render_template, redirect, url_for
import os
import logging
from ..models.qa_system import get_qa_system

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 初始化Flask应用
app = Flask(__name__, template_folder='../../templates', static_folder='../../static')
app.config['JSON_AS_ASCII'] = False  # 支持中文JSON

# 全局问答系统实例
qa_system = None


def init_qa_system():
    """初始化问答系统"""
    global qa_system
    if qa_system is None:
        qa_system = get_qa_system()
    logger.info("问答系统初始化完成")


@app.route('/')
def index():
    """首页"""
    return render_template('index.html')


@app.route('/health')
def health_check():
    """健康检查接口"""
    return jsonify({
        "status": "healthy",
        "message": "AI Model Training and QA System is running",
        "version": "1.0.0"
    })


@app.route('/api/v1/system/info')
def get_system_info():
    """获取系统信息"""
    try:
        system_info = qa_system.get_system_info()
        return jsonify({
            "status": "success",
            "data": system_info
        })
    except Exception as e:
        logger.error(f"获取系统信息失败: {e}")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


@app.route('/api/v1/data/load', methods=['POST'])
def load_data():
    """加载数据文件"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "请求数据不能为空"}), 400

        file_paths = data.get('file_paths')
        if not file_paths or not isinstance(file_paths, list):
            return jsonify({"status": "error", "message": "file_paths必须是一个非空列表"}), 400

        # 验证文件路径
        for file_path in file_paths:
            if not os.path.exists(file_path):
                return jsonify({"status": "error", "message": f"文件不存在: {file_path}"}), 400

        # 加载数据
        result = qa_system.load_data_files(file_paths)

        return jsonify({
            "status": result["status"],
            "message": result["message"],
            "data": result
        })

    except Exception as e:
        logger.error(f"加载数据失败: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/v1/ask', methods=['POST'])
def ask_question():
    """问答接口"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "请求数据不能为空"}), 400

        question = data.get('question')
        if not question:
            return jsonify({"status": "error", "message": "问题不能为空"}), 400

        model = data.get('model')
        top_k = data.get('top_k')

        # 验证参数
        if top_k is not None and (not isinstance(top_k, int) or top_k < 1 or top_k > 20):
            return jsonify({"status": "error", "message": "top_k必须是1-20之间的整数"}), 400

        # 问答
        result = qa_system.ask(question, model, top_k)

        if result["status"] == "error":
            return jsonify({
                "status": "error",
                "message": result["error"]
            }), 500

        return jsonify({
            "status": "success",
            "data": result
        })

    except Exception as e:
        logger.error(f"问答失败: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/v1/search', methods=['POST'])
def search_documents():
    """文档检索接口"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "请求数据不能为空"}), 400

        query = data.get('query')
        if not query:
            return jsonify({"status": "error", "message": "查询不能为空"}), 400

        top_k = data.get('top_k')

        # 验证参数
        if top_k is not None and (not isinstance(top_k, int) or top_k < 1 or top_k > 20):
            return jsonify({"status": "error", "message": "top_k必须是1-20之间的整数"}), 400

        # 检索文档
        results = qa_system.search_documents(query, top_k)

        return jsonify({
            "status": "success",
            "data": {
                "query": query,
                "results": results
            }
        })

    except Exception as e:
        logger.error(f"检索文档失败: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/v1/vector/save', methods=['POST'])
def save_vector_store():
    """保存向量数据库"""
    try:
        data = request.get_json() or {}
        path = data.get('path')

        result = qa_system.save_vector_store(path)

        if result["status"] == "error":
            return jsonify({
                "status": "error",
                "message": result["message"]
            }), 500

        return jsonify({
            "status": "success",
            "message": result["message"]
        })

    except Exception as e:
        logger.error(f"保存向量数据库失败: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/v1/vector/load', methods=['POST'])
def load_vector_store():
    """加载向量数据库"""
    try:
        data = request.get_json() or {}
        path = data.get('path')

        result = qa_system.load_vector_store(path)

        if result["status"] == "error":
            return jsonify({
                "status": "error",
                "message": result["message"]
            }), 500

        return jsonify({
            "status": "success",
            "message": result["message"],
            "data": result
        })

    except Exception as e:
        logger.error(f"加载向量数据库失败: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/v1/documents/clear', methods=['POST'])
def clear_documents():
    """清空文档"""
    try:
        result = qa_system.clear_documents()

        if result["status"] == "error":
            return jsonify({
                "status": "error",
                "message": result["message"]
            }), 500

        return jsonify({
            "status": "success",
            "message": result["message"]
        })

    except Exception as e:
        logger.error(f"清空文档失败: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.errorhandler(404)
def not_found(error):
    """404错误处理"""
    return jsonify({"status": "error", "message": "接口不存在"}), 404


@app.errorhandler(500)
def internal_error(error):
    """500错误处理"""
    return jsonify({"status": "error", "message": "服务器内部错误"}), 500


def create_app():
    """创建应用实例"""
    init_qa_system()
    return app


if __name__ == '__main__':
    # 初始化问答系统
    init_qa_system()

    # 启动Flask应用
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True
    )