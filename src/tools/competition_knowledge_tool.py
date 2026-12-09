"""竞赛知识库检索工具

方案 A：本地实现「竞赛咨询工作流」的知识库检索环节。
- 从 assets/knowledge_base/ 目录加载竞赛规则文档（支持 .md/.txt/.pdf）
- 对用户问题做字符级 bigram 相似度检索，返回 top-k 相关片段
- 未命中时返回固定"检索未命中"标记，由 Agent 输出兜底话术
"""
import os
import re
from typing import List, Dict, Tuple

from langchain.tools import tool

KB_DIR = os.path.join(
    os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects"),
    "assets",
    "knowledge_base",
)
TOP_K = 3
MIN_SCORE = 0.15
CHUNK_MAX_LEN = 500


# ---------------------------------------------------------------- 普通函数
# @tool 内部禁止调用其他 @tool，故检索逻辑全部提取为普通函数，供工具调用
# ----------------------------------------------------------------
def _read_text_file(path: str) -> str:
    """读取文本文件内容（utf-8，带编码兜底）"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(path, "r", encoding="gbk", errors="ignore") as f:
            return f.read()


def _read_pdf_file(path: str) -> str:
    """读取 PDF 文件文字（依赖 pypdf，失败时返回空串）"""
    try:
        from pypdf import PdfReader

        reader = PdfReader(path)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        return ""


def _load_chunks() -> List[Dict[str, str]]:
    """加载知识库目录下所有文档，按段落切分为文本块"""
    chunks: List[Dict[str, str]] = []
    if not os.path.isdir(KB_DIR):
        return chunks

    for fname in sorted(os.listdir(KB_DIR)):
        fpath = os.path.join(KB_DIR, fname)
        if not os.path.isfile(fpath):
            continue
        ext = os.path.splitext(fname)[1].lower()
        if ext == ".txt" or ext == ".md":
            content = _read_text_file(fpath)
        elif ext == ".pdf":
            content = _read_pdf_file(fpath)
        else:
            continue
        if not content.strip():
            continue

        # 按空行分段，长段落继续切分
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", content) if p.strip()]
        for para in paragraphs:
            para = re.sub(r"\s+", " ", para).strip()
            if not para:
                continue
            for i in range(0, len(para), CHUNK_MAX_LEN):
                piece = para[i : i + CHUNK_MAX_LEN].strip()
                if piece:
                    chunks.append({"source": fname, "text": piece})
    return chunks


def _bigrams(text: str) -> set:
    """生成字符级 bigram 集合（中文友好的轻量检索特征）"""
    cleaned = re.sub(r"[\s,，。；;：:、！？!?（）()【】\[\]\"'“”‘’]", "", text.lower())
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def _score_chunk(query_bigrams: set, chunk_text: str) -> float:
    """计算查询与文本块的相似度：bigram 交集 / 查询 bigram 数"""
    chunk_bigrams = _bigrams(chunk_text)
    if not query_bigrams or not chunk_bigrams:
        return 0.0
    inter = len(query_bigrams & chunk_bigrams)
    return inter / len(query_bigrams)


def _search(query: str, top_k: int = TOP_K) -> List[Tuple[float, Dict[str, str]]]:
    """检索知识库，返回按相似度降序的命中块（分数低于阈值则视为未命中）"""
    query = (query or "").strip()
    if not query:
        return []

    chunks = _load_chunks()
    if not chunks:
        return []

    q_bigrams = _bigrams(query)
    scored = [(_score_chunk(q_bigrams, ch["text"]), ch) for ch in chunks]
    scored = [(s, ch) for s, ch in scored if s >= MIN_SCORE]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


# ---------------------------------------------------------------- 工具
@tool
def competition_knowledge_search(query: str) -> str:
    """检索竞赛知识库，获取 GESP、CSP-J/S、NOIP 等赛事的报名时间、考试费用、晋级规则等官方信息。

    输入用户咨询问题，返回知识库中的相关检索片段；若知识库中无相关内容则返回"检索未命中"。
    """
    hits = _search(query)
    if not hits:
        return "检索未命中"

    lines = []
    for i, (score, ch) in enumerate(hits, start=1):
        snippet = ch["text"]
        if len(snippet) > 300:
            snippet = snippet[:300] + "…"
        lines.append(f"{i}. [{ch['source']}] {snippet}")
    return "检索命中，相关信息片段如下：\n" + "\n".join(lines)