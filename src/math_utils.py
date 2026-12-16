import re
from math_verify import parse, verify


def extract_boxed(text: str) -> str:
    if not text:
        return ''
    idx = text.rfind('\\boxed{')
    if idx == -1:
        idx = text.rfind('\boxed{')
        if idx == -1:
            return ''
        prefix_len = len('\boxed{')
    else:
        prefix_len = len('\\boxed{')
    depth = 0
    start = idx + prefix_len
    for j in range(start, len(text)):
        ch = text[j]
        if ch == '{':
            depth += 1
        elif ch == '}':
            if depth == 0:
                return text[start:j].strip()
            depth -= 1
    return ''


def extract_answer(text: str) -> str:
    boxed = extract_boxed(text)
    if boxed:
        return boxed
    # Fallback: look for 'Final Answer:' or 'The answer is'
    patterns = [r"(?:final answer|the answer is|therefore,?\s*the answer is)\s*[:=]?\s*[$]?([^\n.$]+)[$]?"]
    for pat in patterns:
        m = re.findall(pat, text, flags=re.IGNORECASE)
        if m:
            return m[-1].strip()
    return ''


def is_math_correct(completion: str, gold_answer: str) -> float:
    pred = extract_answer(completion)
    if not pred:
        return 0.0
    g = gold_answer.strip()
    if pred.strip() == g:
        return 1.0
    # Normalize minor spacing / dollar signs
    p_norm = pred.replace(' ', '').strip('$')
    g_norm = g.replace(' ', '').strip('$')
    if p_norm == g_norm:
        return 1.0
    try:
        parsed_gold = parse(f'$')
        parsed_pred = parse(f'$')
        if verify(parsed_gold, parsed_pred):
            return 1.0
    except Exception:
        pass
    try:
        if verify(parse(g), parse(pred)):
            return 1.0
    except Exception:
        pass
    return 0.0


_BOILERPLATE_RE = re.compile(
    r'^(?:sure[,!\.]?|certainly[,!\.]?|let\'?s solve this(?: problem)?(?: step by step)?[:\.]?|to solve this(?: problem)?[,:]?)\s*',
    flags=re.IGNORECASE,
)


def extract_strategy_skeleton(text: str) -> str:
    """Strip final boxed answer and generic filler so embeddings capture reasoning strategy."""
    if not text:
        return ''
    # Remove <think> tags if any
    s = re.sub(r'</?think>', ' ', text)
    # Remove boxed final answer to prevent answer string dominating embedding
    s = re.sub(r'\boxed\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', ' [ANS] ', s)
    lines = []
    for raw_line in s.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = _BOILERPLATE_RE.sub('', line).strip()
        if not line:
            continue
        lines.append(line)
    # Keep concise structural reasoning (first ~1200 chars after cleaning)
    cleaned = ' '.join(lines)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned[:1200] if cleaned else text[:600]
