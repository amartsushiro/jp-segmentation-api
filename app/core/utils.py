"""Utility functions for Japanese text processing."""

import re


def remove_japanese_punctuation(text: str) -> str:
    """Remove Japanese punctuation and full-width symbols.

    Filters traditional Japanese punctuation and full-width
    symbols, returning a cleaned string.

    Args:
        text: Japanese text string containing punctuation.

    Returns:
        Cleaned text string without punctuation characters.
    """
    pattern = re.compile(
        r"["
        r"\u3001-\u3003"  # 、 。 〃
        r"\u3008-\u3011"  # 〈 〉 《 》 「 」 『 』 【 】
        r"\u3014-\u301F"  # 〔 〕 〖 〗 〘 〙 〚 〛 〜 〝 〞 〟
        r"\u3030\u303D"  # 〰 〽
        r"\u30FB"  # ・
        r"\uFF01-\uFF0F"  # ！ ＂ ＃ ＄ ％ ＆ ＇ （ ） ＊ ＋ ， － ． ／
        r"\uFF1A-\uFF20"  # ： ； ＜ ＝ ＞ ？ ＠
        r"\uFF3B-\uFF40"  # ［ ＼ ］ ＾ ＿ ｀
        r"\uFF5B-\uFF65"  # ｛ ｜ ｝ ～ ｟ ｠ ｡ ｢ ｣ ､ ･
        r"]"
    )

    cleaned_sentence = pattern.sub("", text)
    return cleaned_sentence
