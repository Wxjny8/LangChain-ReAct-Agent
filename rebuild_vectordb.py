#!/usr/bin/env python
"""
一键重建向量库脚本
--------------------
用途：修改 data/ 目录下的知识库文档后，运行此脚本清理旧缓存并重新向量化。
操作：
  1. 删除 chroma_db/ 向量库持久化目录
  2. 删除 md5.txt 文档去重记录
  3. 重新扫描 data/ 目录，加载所有 .txt/.pdf 文件到向量库

使用：python rebuild_vectordb.py
"""
import sys
import shutil
import os

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag.vector_store import rebuild_vectordb

if __name__ == '__main__':
    print("=" * 55)
    print("  向量库一键重建")
    print("=" * 55)
    print()
    print("即将执行：")
    print("  1. 删除 chroma_db/")
    print("  2. 删除 md5.txt")
    print("  3. 重新扫描 data/ 目录下所有 .txt/.pdf 文件")
    print("  4. 切片 → 向量化 → 存入 Chroma → 构建 BM25 索引")
    print()
    confirm = input("确认重建？(y/N): ").strip().lower()
    if confirm == "y":
        total = rebuild_vectordb()
        if total == 0:
            print()
            print("可能的排查方向：")
            print("  1. 检查 data/ 目录下是否有 .txt 或 .pdf 文件")
            print("  2. 检查 BGE 嵌入模型是否已下载（首次需联网）")
            print("  3. 如在国内，设置 set HF_ENDPOINT=https://hf-mirror.com")
    else:
        print("已取消。")
