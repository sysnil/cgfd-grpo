from collections import Counter
import re

try:
    from math_verify import parse, verify
except ImportError:  # Allows unit testing text/skeleton helpers without math_verify installed
    parse = None
    verify = None


_VERIFIER_ERROR_COUNTS: Counter = Counter()
_VERIFIER_ERROR_SAMPLES: list[dict] = []
_MAX_ERROR_SAMPLES = 10


def _record_verifier_error(stage: str, exc: Exception, gold: str, pred: str) -> None:
    key = f'{stage}:{type(exc).__name__}'
    _VERIFIER_ERROR_COUNTS[key] += 1
    if len(_VERIFIER_ERROR_SAMPLES) < _MAX_ERROR_SAMPLES:
        _VERIFIER_ERROR_SAMPLES.append({
            'stage': stage,
            'error': type(exc).__name__,
            'gold': gold[:60],
            'pred': pred[:60],
        })


def get_verifier_error_stats() -> dict:
    """Return aggregated math_verify exception counts and capped diagnostic samples."""
    return {
        'counts': dict(_VERIFIER_ERROR_COUNTS),
        'samples': list(_VERIFIER_ERROR_SAMPLES),
    }


def extract_boxed(text: str) -> str:
    """Extract the content of the last balanced \\boxed{...} expression."""
    if not text:
        return ''
    prefix = '\\boxed{'
    idx = text.rfind(prefix)
    if idx == -1:
        return ''
    depth = 0
    start = idx + len(prefix)
    for j in range(start, len(text)):
        ch = text[j]
        if ch == '{':
            depth += 1
        elif ch == '}':
            if depth == 0:
                return text[start:j].strip()
            depth -= 1
    return ''


def strip_boxed_answers(text: str, placeholder: str = ' [ANS] ') -> str:
    """Replace every balanced \\boxed{...} expression (including nested braces) with placeholder."""
    if not text:
        return ''
    prefix = '\\boxed{'
    out = []
    i = 0
    n = len(text)
    while i < n:
        idx = text.find(prefix, i)
        if idx == -1:
            out.append(text[i:])
            break
        out.append(text[i:idx])
        depth = 0
        j = idx + len(prefix)
        closed = False
        while j < n:
            ch = text[j]
            if ch == '{':
                depth += 1
            elif ch == '}':
                if depth == 0:
                    out.append(placeholder)
                    i = j + 1
                    closed = True
                    break
                depth -= 1
            j += 1
        if not closed:
            # Unterminated \boxed{ — mask remainder of line
            nl = text.find('\n', idx)
            out.append(placeholder)
            i = n if nl == -1 else nl
    return ''.join(out)


# Fallback pattern preserving decimals (e.g., 0.75), negatives (-3.5), fractions, and $...$
_FALLBACK_ANS_RE = re.compile(
    r'(?:final answer|the answer is|therefore,?\s*the answer is)\s*[:=]?\s*'
    r'(?:\$([^$\n]+)\$|([^\n]+))',
    flags=re.IGNORECASE,
)


def extract_answer(text: str) -> str:
    boxed = extract_boxed(text)
    if boxed:
        return boxed
    matches = _FALLBACK_ANS_RE.findall(text)
    if matches:
        math_grp, plain_grp = matches[-1]
        cand = (math_grp or plain_grp).strip()
        # Strip trailing sentence punctuation without truncating decimals like 0.75
        cand = re.sub(r'[.,;!?]+$', '', cand).strip()
        return cand
    return ''


def is_math_correct(completion: str, gold_answer: str) -> float:
    pred = extract_answer(completion)
    if not pred:
        return 0.0
    g = gold_answer.strip()
    if pred.strip() == g:
        return 1.0
    p_norm = pred.replace(' ', '').strip('$')
    g_norm = g.replace(' ', '').strip('$')
    if p_norm == g_norm:
        return 1.0
    if parse is None or verify is None:
        return 0.0
    try:
        parsed_gold = parse(f'${g_norm}$')
        parsed_pred = parse(f'${p_norm}$')
        if parsed_gold and parsed_pred and verify(parsed_gold, parsed_pred):
            return 1.0
    except Exception as exc:
        _record_verifier_error('dollar_wrapped', exc, g_norm, p_norm)
    try:
        parsed_gold = parse(g)
        parsed_pred = parse(pred)
        if parsed_gold and parsed_pred and verify(parsed_gold, parsed_pred):
            return 1.0
    except Exception as exc:
        _record_verifier_error('raw', exc, g, pred)
    return 0.0


_BOILERPLATE_RE = re.compile(
    r"^(?:sure[,!\.]?|certainly[,!\.]?|let'?s solve this(?: problem)?(?: step by step)?[:\.]?|to solve this(?: problem)?[,:]?)\s*",
    flags=re.IGNORECASE,
)


def extract_strategy_skeleton(text: str) -> str:
    """Strip <think> tags, balanced \\boxed{...} answers, and boilerplate so embeddings capture strategy."""
    if not text:
        return ''
    s = re.sub(r'</?think>', ' ', text)
    s = strip_boxed_answers(s, placeholder=' [ANS] ')
    lines = []
    for raw_line in s.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = _BOILERPLATE_RE.sub('', line).strip()
        if not line:
            continue
        lines.append(line)
    cleaned = ' '.join(lines)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned[:1200] if cleaned else text[:600]
