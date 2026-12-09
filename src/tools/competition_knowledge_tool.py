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
TOP_K = 5
MIN_SCORE = 0.15
CHUNK_MAX_LEN = 500
# 综合评分权重: bigram 相似度 + 查询词/子串精确命中
BIGRAM_WEIGHT = 0.5
TOKEN_WEIGHT = 0.5

# 中文疑问/虚词停用词（低频信息量，检索时过滤以免稀释核心词）
STOP_TOKENS = {
    "什么", "时候", "怎么", "多少", "哪些", "哪里", "哪儿", "多久",
    "如何", "是否", "请问", "一下", "时间", "日期", "介绍", "了解",
    "一下", "一个", "关于", "这个", "那个", "相关", "信息",
}

# 疑问短语整体清洗（先于双字切分执行，避免产生"么时/候报"等噪音）
STOP_PHRASES = (
    "什么时候", "多少钱", "怎么样", "什么样", "为什么", "怎么办",
    "怎么", "如何", "多少", "哪些", "哪里", "哪儿", "多久",
    "什么", "为什么", "是否", "请问", "一下",
)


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


def _parse_content(content: str) -> List[str]:
    """解析文档内容，按段落切分；同时让每个内容块携带最近的标题文本作上下文.

    例如文档:
        ### 💻 CSP-J：报名日期与费用
        **报名日期（2026年）** 第一轮报名通常在 7 月启动...
    会产出块: "### 💻 CSP-J：报名日期与费用 **报名日期（2026年）** ..."
    这样"日期明细块"也包含 "CSP-J" 字样，赛事类查询可以命中。
    """
    chunks: List[str] = []
    current_title = ""
    buffer: List[str] = []

    def flush() -> None:
        nonlocal buffer
        if not buffer:
            return
        para = re.sub(r"\s+", " ", "\n".join(buffer)).strip()
        buffer = []
        if not para:
            return
        full = para
        if current_title and current_title not in para:
            full = current_title + " " + para
        for i in range(0, len(full), CHUNK_MAX_LEN):
            piece = full[i : i + CHUNK_MAX_LEN].strip()
            if piece:
                chunks.append(piece)

    for line in content.split("\n"):
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        # 识别 Markdown 标题（# 开头）或文档内的大标题（📘/💻 等）
        if re.match(r"^#{1,6}\s+.*", stripped) or re.match(r"^[📘💻⭐📌]", stripped):
            flush()
            current_title = re.sub(r"^#{1,6}\s*", "", stripped).strip()
            continue
        buffer.append(stripped)
    flush()
    return chunks


def _load_chunks() -> List[Dict[str, str]]:
    """加载知识库目录下所有文档，按段落切分为文本块（携带标题上下文）"""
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

        for piece in _parse_content(content):
            chunks.append({"source": fname, "text": piece})
    return chunks


def _bigrams(text: str) -> set:
    """生成字符级 bigram 集合（中文友好的轻量检索特征）"""
    cleaned = re.sub(r"[\s,，。；;：:、！？!?（）()【】\[\]\"'“”‘’]", "", text.lower())
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def _clean_query(query: str) -> str:
    """清洗查询：移除疑问/虚词短语，避免稀释核心关键词权重"""
    q = (query or "").lower()
    for phrase in STOP_PHRASES:
        q = q.replace(phrase, "")
    return q.strip()


def _query_tokens(query: str) -> list:
    """从查询中提取有意义的词/子串。

    - 连续字母数字串（如 GESP/CSP-J）整体为一个 token，权重不超过 2（避免高频词主导）
    - 连续中文串按双字词拆分（如"报名费用" → 报名/名费/费用），每个权重 1
    """
    query = _clean_query(query)
    tokens = []
    for tok in re.findall(r"[a-zA-Z0-9]+", query.lower()):
        if len(tok) >= 2:
            tokens.append((tok, min(len(tok), 2)))
    for tok in re.findall(r"[\u4e00-\u9fff]{2,}", query.lower()):
        for i in range(len(tok) - 1):
            token = tok[i : i + 2]
            if token not in STOP_TOKENS:
                tokens.append((token, 1))
    return tokens


def _token_hit_score(query_tokens: list, chunk_text: str) -> float:
    """查询词在文本块中的精确命中率（长词权重更高）"""
    if not query_tokens:
        return 0.0
    text_lower = chunk_text.lower()
    total = sum(w for _, w in query_tokens)
    hit = sum(w for tok, w in query_tokens if tok in text_lower)
    return hit / total if total else 0.0


def _score_chunk(query_bigrams: set, query_tokens: list, chunk_text: str) -> float:
    """综合评分：bigram 相似度 + 查询词精确命中"""
    chunk_bigrams = _bigrams(chunk_text)
    bg_score = 0.0
    if query_bigrams and chunk_bigrams:
        inter = len(query_bigrams & chunk_bigrams)
        bg_score = inter / len(query_bigrams)
    tok_score = _token_hit_score(query_tokens, chunk_text)
    return BIGRAM_WEIGHT * bg_score + TOKEN_WEIGHT * tok_score


def _search(query: str, top_k: int = TOP_K) -> List[Tuple[float, Dict[str, str]]]:
    """检索知识库，返回按相似度降序的命中块（分数低于阈值则视为未命中）"""
    query = (query or "").strip()
    if not query:
        return []

    chunks = _load_chunks()
    if not chunks:
        return []

    q_bigrams = _bigrams(query)
    q_tokens = _query_tokens(query)
    scored = [(_score_chunk(q_bigrams, q_tokens, ch["text"]), ch) for ch in chunks]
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