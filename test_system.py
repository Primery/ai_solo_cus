#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
系统测试脚本
验证AI模型训练和问答系统的基本功能
"""

import os
import sys

# 添加src目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.models.qa_system import get_qa_system


def test_system():
    """测试系统基本功能"""
    print("=" * 60)
    print("AI模型训练和问答系统测试")
    print("=" * 60)

    try:
        # 创建问答系统实例
        print("1. 创建问答系统实例...")
        qa_system = get_qa_system()
        print("   [OK] 成功创建问答系统实例")

        # 获取系统信息
        print("\n2. 获取系统信息...")
        system_info = qa_system.get_system_info()
        print(f"   [OK] 文档数量: {system_info['document_count']}")
        print(f"   [OK] 默认模型: {system_info['model_info']['default_model']}")
        print(f"   [OK] 系统状态: {system_info['status']}")

        # 加载示例数据
        print("\n3. 加载示例数据...")
        sample_file = "data/sample_data.csv"
        if os.path.exists(sample_file):
            result = qa_system.load_data_files([sample_file])
            if result["status"] == "success":
                print(f"   [OK] {result['message']}")
                print(f"   [OK] 添加文档数量: {result.get('added_count', 0)}")
            else:
                print(f"   [ERROR] 加载数据失败: {result['message']}")
        else:
            print(f"   [WARNING] 示例数据文件不存在: {sample_file}")

        # 再次获取系统信息
        print("\n4. 再次获取系统信息...")
        system_info = qa_system.get_system_info()
        print(f"   [OK] 文档数量: {system_info['document_count']}")
        print(f"   [OK] 系统状态: {system_info['status']}")

        # 测试问答功能（如果有文档）
        if system_info['document_count'] > 0:
            print("\n5. 测试问答功能...")
            question = "什么是人工智能？"
            result = qa_system.ask(question)

            if result["status"] == "success":
                print(f"   [OK] 问题: {result['question']}")
                print(f"   [OK] 回答: {result['answer'][:100]}...")
                print(f"   [OK] 使用模型: {result['model']}")
            else:
                print(f"   [ERROR] 问答失败: {result['error']}")
        else:
            print("\n5. 跳过问答测试（无文档数据）")

        # 测试文档检索
        print("\n6. 测试文档检索...")
        search_results = qa_system.search_documents("人工智能", top_k=3)
        print(f"   [OK] 检索到 {len(search_results)} 个相关文档")

        if search_results:
            for i, result in enumerate(search_results[:2], 1):
                print(f"   文档{i}相似度: {result['similarity']:.4f}")
                print(f"   内容预览: {result['text'][:50]}...")

        print("\n" + "=" * 60)
        print("所有测试完成！")
        print("=" * 60)

    except Exception as e:
        print(f"\n[ERROR] 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True


if __name__ == "__main__":
    success = test_system()
    exit(0 if success else 1)