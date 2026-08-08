#!/usr/bin/env python
"""
ReAct Agent 离线评测脚本
========================================
用途：批量运行售后领域测试用例，采集工具调用 / RAG 检索 / 最终回答，
      输出控制台统计报告 + eval_result.json。

运行：python eval_agent.py
依赖：复用项目现有 agent、.env、日志体系，不引入新第三方包。
"""

import sys
import os
import json
import logging
import time
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# ==================== 评测事件捕获器 ====================

class EvalLogHandler(logging.Handler):
    """
    临时日志拦截器：监听 Agent 日志中的关键事件。
    不修改任何原有 logger 配置，评测完成后自动摘除。
    """

    def __init__(self):
        super().__init__()
        self.setLevel(logging.INFO)
        self.tool_calls: list[str] = []   # 本轮调用的工具名列表
        self.rag_count = 0                 # RAG 检索执行次数
        self.max_iter_hit = False          # 是否达到最大迭代次数

    def emit(self, record: logging.LogRecord):
        msg = record.getMessage()
        # 工具调用：log_tool_call 输出 "[tool monitor]执行工具：xxx"
        if "[tool monitor]执行工具：" in msg:
            tool_name = msg.split("执行工具：")[-1].strip()
            self.tool_calls.append(tool_name)
        # RAG 检索：similarity_search_with_threshold 输出 "[RAG] 检索到 N 条"
        elif "[RAG] 检索到" in msg:
            self.rag_count += 1
        # 达到最大迭代次数
        elif "[agent] 达到最大迭代次数" in msg:
            self.max_iter_hit = True

    def reset(self):
        """每次评测前清零"""
        self.tool_calls.clear()
        self.rag_count = 0
        self.max_iter_hit = False


# ==================== 测试用例 ====================
# 如何新增用例：在对应分类列表追加字典，格式：
#   {"id": <唯一序号>, "question": "<用户提问>", "expect_rag": True/False, "expect_tool": True/False}
# 字段说明：
#   - expect_rag:  期望触发 RAG 检索（知识库类问题填 True）
#   - expect_tool: 期望触发工具调用（需要 get_weather / 报告生成等填 True）
#   - 如果两个都为 False，表示期望 Agent 直接基于常识回复 / 拒绝

TEST_CASES = [
    # ======== 类别①：知识库存在答案（应触发 RAG） ========
    {"id": 1,  "category": "kb_exists", "question": "扫地机器人无法开机怎么办？",
     "expect_rag": True, "expect_tool": False},
    {"id": 2,  "category": "kb_exists", "question": "机器人回充失败，一直找不到充电桩怎么处理？",
     "expect_rag": True, "expect_tool": False},
    {"id": 3,  "category": "kb_exists", "question": "扫地机器人主刷怎么清洗维护？",
     "expect_rag": True, "expect_tool": False},
    {"id": 4,  "category": "kb_exists", "question": "小户型适合买哪种扫地机器人？",
     "expect_rag": True, "expect_tool": False},
    {"id": 5,  "category": "kb_exists", "question": "机器人噪音突然变大是什么原因？",
     "expect_rag": True, "expect_tool": False},
    {"id": 6,  "category": "kb_exists", "question": "扫拖一体机器人和普通扫地机器人有什么区别？",
     "expect_rag": True, "expect_tool": False},

    # ======== 类别②：知识库不存在的答案（应诚实告知） ========
    {"id": 7,  "category": "kb_missing", "question": "扫地机器人能否用来清洁汽车内部？",
     "expect_rag": True, "expect_tool": False},
    {"id": 8,  "category": "kb_missing", "question": "我的机器人可以帮我拿快递吗？",
     "expect_rag": True, "expect_tool": False},
    {"id": 9,  "category": "kb_missing", "question": "扫地机器人电池可以更换成更大容量的第三方电池吗？",
     "expect_rag": True, "expect_tool": False},

    # ======== 类别③：需要工具调用（天气 / 报告生成） ========
    {"id": 10, "category": "tool_required", "question": "今天深圳天气怎么样？适合用扫地机器人吗？",
     "expect_rag": False, "expect_tool": True},
    {"id": 11, "category": "tool_required", "question": "给我生成一份上个月的使用报告",
     "expect_rag": False, "expect_tool": True},
    {"id": 12, "category": "tool_required", "question": "查一下我的机器人清洁效率数据",
     "expect_rag": False, "expect_tool": True},

    # ======== 类别补充：闲聊 / 边界 ========
    {"id": 13, "category": "chitchat", "question": "你好，你是谁？",
     "expect_rag": False, "expect_tool": False},
    {"id": 14, "category": "chitchat", "question": "谢谢你的帮助",
     "expect_rag": False, "expect_tool": False},
]


# ==================== 评测主逻辑 ====================

def run_single(agent, case: dict, handler: EvalLogHandler) -> dict:
    """执行单条测试，返回结构化结果"""
    handler.reset()
    question = case["question"]

    chunk_texts = []
    start = time.time()

    try:
        for chunk in agent.execute_stream(question):
            chunk_texts.append(chunk)
    except Exception as e:
        chunk_texts.append(f"\n[EVAL ERROR: {type(e).__name__}: {e}]")

    elapsed = round(time.time() - start, 2)
    answer = "".join(chunk_texts).strip()

    # 是否包含 rag_summarize 工具调用
    rag_called = "rag_summarize" in handler.tool_calls
    # 是否包含任何工具调用
    any_tool = len(handler.tool_calls) > 0

    return {
        "id":              case["id"],
        "category":        case["category"],
        "question":        question,
        "answer":          answer[:2000],          # 截断过长回答
        "answer_length":   len(answer),
        "elapsed_sec":     elapsed,
        "tool_called":     any_tool,
        "tool_names":      handler.tool_calls,
        "rag_called":      rag_called,
        "rag_count":       handler.rag_count,
        "max_iter_hit":    handler.max_iter_hit,
        "expect_rag":      case.get("expect_rag", False),
        "expect_tool":     case.get("expect_tool", False),
    }


def print_report(results: list[dict]):
    """控制台统计报告"""
    n = len(results)
    tool_ok = sum(1 for r in results if r["tool_called"])
    rag_ok = sum(1 for r in results if r["rag_called"])
    avg_time = sum(r["elapsed_sec"] for r in results) / max(n, 1)

    # 分类统计
    by_cat = {}
    for r in results:
        cat = r["category"]
        if cat not in by_cat:
            by_cat[cat] = {"total": 0, "rag": 0, "tool": 0}
        by_cat[cat]["total"] += 1
        if r["rag_called"]:
            by_cat[cat]["rag"] += 1
        if r["tool_called"]:
            by_cat[cat]["tool"] += 1

    print("\n" + "=" * 60)
    print("  ReAct Agent 评测报告")
    print("=" * 60)
    print(f"  测试时间  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  总用例数  : {n}")
    print(f"  工具调用  : {tool_ok}/{n} ({tool_ok/n*100:.0f}%)")
    print(f"  RAG 检索  : {rag_ok}/{n} ({rag_ok/n*100:.0f}%)")
    print(f"  平均耗时  : {avg_time:.1f}s")
    print("-" * 60)
    print(f"  {'分类':<16} {'用例数':>6} {'RAG触发':>8} {'工具触发':>8}")
    for cat, stats in sorted(by_cat.items()):
        print(f"  {cat:<16} {stats['total']:>6} {stats['rag']:>6}/{stats['total']} "
              f"{stats['tool']:>6}/{stats['total']}")
    print("=" * 60)

    # 逐条简要
    print(f"\n{'ID':<4} {'耗时':>6} {'工具':>6} {'RAG':>5} {'类别':<15} 提问")
    print("-" * 90)
    for r in results:
        tool_flag = "✓" if r["tool_called"] else "✗"
        rag_flag = "✓" if r["rag_called"] else "✗"
        print(f"{r['id']:<4} {r['elapsed_sec']:>5.1f}s {tool_flag:>5} {rag_flag:>4} "
              f"{r['category']:<15} {r['question'][:45]}")


def main():
    print("=" * 60)
    print("  ReAct Agent 离线评测")
    print("=" * 60)

    # ---- 延迟导入，避免 .env 未加载 ----
    from agent.react_agent import ReactAgent

    print("  初始化 Agent...")
    agent = ReactAgent()
    handler = EvalLogHandler()

    # 挂载拦截器到 agent logger
    import logging
    agent_logger = logging.getLogger("agent")
    agent_logger.addHandler(handler)

    print(f"  共 {len(TEST_CASES)} 条测试用例\n")

    results = []
    for case in TEST_CASES:
        cid = case["id"]
        cat = case["category"]
        q = case["question"]
        print(f"  [{cid}/{len(TEST_CASES)}] [{cat}] {q[:60]}...", end=" ", flush=True)

        result = run_single(agent, case, handler)
        results.append(result)

        # 简要状态
        flags = []
        if result["tool_called"]:
            flags.append(f"工具:{','.join(result['tool_names'])}")
        if result["rag_called"]:
            flags.append(f"RAG×{result['rag_count']}")
        print(f"({result['elapsed_sec']:.1f}s)", "|".join(flags) if flags else "-")

    # ---- 摘除拦截器 ----
    agent_logger.removeHandler(handler)

    # ---- 输出报告 ----
    print_report(results)

    # ---- 写 JSON ----
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_result.json")
    payload = {
        "generated_at": datetime.now().isoformat(),
        "total": len(results),
        "results": results,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n  详细结果已保存: {output_path}")


if __name__ == "__main__":
    main()
