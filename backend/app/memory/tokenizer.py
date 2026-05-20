import re

import jieba


_ASCII_TERM_PATTERN = re.compile(r"[a-zA-Z][a-zA-Z0-9_]*")


def tokenize_for_search(text: str) -> list[str]:
    normalized = text.strip().lower()
    if not normalized:
        return []

    protected_terms = _ASCII_TERM_PATTERN.findall(normalized)
    tokens = [token.strip().lower() for token in jieba.lcut(normalized)]
    tokens.extend(protected_terms)

    return _dedupe(
        token
        for token in tokens
        if token and not token.isspace() and not _is_punctuation(token)
    )


def normalize_search_text(text: str) -> str:
    return " ".join(tokenize_for_search(text))


def _is_punctuation(token: str) -> bool:
    return all(not character.isalnum() and not "\u4e00" <= character <= "\u9fff" for character in token)


def _dedupe(tokens) -> list[str]:
    seen = set()
    result = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result
