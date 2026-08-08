from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from agent.react_agent import ReactAgent
from utils.config_handler import chroma_conf, agent_conf
from rag.rag_service import RagSummarizeService
from utils.chat_store import (
    init_db, create_session, list_sessions, get_messages, save_messages, delete_session,
)

st.set_page_config(page_title="智扫通 · 智能客服", page_icon="🤖", layout="wide")

# ==================== 会话持久化初始化 ====================
if "db_ready" not in st.session_state:
    init_db()
    st.session_state["db_ready"] = True

if "session_id" not in st.session_state:
    sessions = list_sessions()
    if sessions:
        st.session_state["session_id"] = sessions[0]["id"]
    else:
        st.session_state["session_id"] = create_session()

if "messages" not in st.session_state:
    st.session_state["messages"] = get_messages(st.session_state["session_id"])

# ==================== 侧边栏 ====================
with st.sidebar:
    # ---- 会话管理 ----
    st.subheader("💬 会话列表")

    sessions = list_sessions()
    session_options = {s["id"]: f"{s['name']} ({s['created_at'][:10]})" for s in sessions}
    current_idx = 0
    for i, s in enumerate(sessions):
        if s["id"] == st.session_state["session_id"]:
            current_idx = i
            break

    selected_label = st.selectbox(
        "选择会话",
        options=list(session_options.values()),
        index=current_idx if session_options else 0,
        label_visibility="collapsed",
        key="session_selector",
    )

    # 反查选中的 session_id
    selected_id = None
    for sid, label in session_options.items():
        if label == selected_label:
            selected_id = sid
            break

    # 切换会话时加载历史消息
    if selected_id and selected_id != st.session_state["session_id"]:
        st.session_state["session_id"] = selected_id
        st.session_state["messages"] = get_messages(selected_id)
        st.rerun()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("➕ 新建", use_container_width=True, help="创建新会话"):
            new_id = create_session()
            st.session_state["session_id"] = new_id
            st.session_state["messages"] = []
            st.rerun()
    with col2:
        if st.button("🗑️ 删除", use_container_width=True, help="删除当前会话"):
            if len(sessions) > 1:
                delete_session(st.session_state["session_id"])
                remaining = list_sessions()
                if remaining:
                    st.session_state["session_id"] = remaining[0]["id"]
                    st.session_state["messages"] = get_messages(remaining[0]["id"])
                else:
                    new_id = create_session()
                    st.session_state["session_id"] = new_id
                    st.session_state["messages"] = []
                st.rerun()
            else:
                st.warning("至少保留一个会话")

    st.divider()

    # ---- 参数配置（原有逻辑） ----
    st.title("⚙️ 参数配置")

    st.markdown("### 检索设置")
    top_k = st.slider("检索片段数 (top_k)", 1, 10,
                      value=int(chroma_conf["k"]),
                      help="每次 RAG 检索返回的最大文档片段数")

    similarity_threshold = st.slider("相似度阈值", 0.0, 1.0, step=0.05,
                                     value=float(agent_conf["rag_similarity_threshold"]),
                                     help="低于此值的检索结果将被丢弃，减少无关内容")

    st.markdown("### 模型设置")
    temperature = st.slider("Temperature", 0.0, 2.0, step=0.05,
                            value=float(agent_conf["llm_temperature"]),
                            help="越高越有创造性，越低越保守")

    max_iterations = st.slider("最大工具调用轮次", 1, 15,
                               value=int(agent_conf["max_iterations"]),
                               help="Agent 最多调用多少次工具后停止推理")

    st.markdown("### 操作")
    if st.button("🗑️ 清空当前对话", use_container_width=True):
        st.session_state["messages"] = []
        save_messages(st.session_state["session_id"], [])
        st.rerun()

    st.divider()
    st.caption("基于 LangChain ReAct Agent + RAG | DeepSeek + BGE Embedding")


# ==================== 主界面 ====================
st.title("🤖 智扫通机器人智能客服")
st.caption("基于 LangChain ReAct Agent + RAG 检索增强 | DeepSeek")

if "agent" not in st.session_state:
    st.session_state["agent"] = ReactAgent()

if "rag_sources" not in st.session_state:
    st.session_state["rag_sources"] = []

# 历史消息
for message in st.session_state["messages"]:
    st.chat_message(message["role"]).write(message["content"])

prompt = st.chat_input()

if prompt:
    # 实时覆盖配置参数
    chroma_conf["k"] = top_k
    agent_conf["rag_similarity_threshold"] = similarity_threshold
    agent_conf["llm_temperature"] = temperature
    agent_conf["max_iterations"] = max_iterations

    st.chat_message("user").write(prompt)
    st.session_state["messages"].append({"role": "user", "content": prompt})

    # 传递历史对话上下文给 Agent（多轮对话）
    history_context = st.session_state["messages"][:-1]  # 除当前消息外的历史

    response_messages: list[str] = []
    with st.spinner("智能客服思考中..."):
        res_stream = st.session_state["agent"].execute_stream(
            prompt, chat_history=history_context if history_context else None
        )

        def stream_generator(generator, cache_list):
            for chunk in generator:
                cache_list.append(chunk)
                for char in chunk:
                    yield char

        st.chat_message("assistant").write_stream(stream_generator(res_stream, response_messages))

    full_response = "".join(response_messages)
    st.session_state["messages"].append({"role": "assistant", "content": full_response})

    # 持久化保存到 SQLite
    save_messages(st.session_state["session_id"], st.session_state["messages"])

    # ---- 展示 RAG 检索溯源 ----
    try:
        from rag.rag_service import RagSummarizeService as RSS
        rag = RSS()
        sources = rag.last_sources
        if sources:
            with st.expander(f"📚 RAG 检索溯源 — 共 {len(sources)} 条参考片段", expanded=False):
                for i, doc in enumerate(sources, 1):
                    sim = doc.metadata.get("_similarity", "N/A")
                    src = doc.metadata.get("source", "未知来源")
                    st.caption(f"**片段 {i}** | 相似度: {sim} | 来源: {src}")
                    st.info(doc.page_content)
        else:
            with st.expander("📚 RAG 检索溯源", expanded=False):
                st.caption("本次对话未触发 RAG 检索")
    except Exception:
        pass

    st.rerun()
