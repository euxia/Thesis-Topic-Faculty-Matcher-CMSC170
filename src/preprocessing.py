"""Small custom English tokenizer/stemmer; deliberately not a Porter implementation.

Rules: -ies -> y; strip -ing/-ed on sufficiently long words and collapse
terminal doubled consonants except l/s/z; remove plural -es after s/x/z/ch/sh,
otherwise plural -s (except ss/us/is); remove terminal -e on words longer than
four characters. No synonym expansion or learned linguistic model is used.
"""

from pathlib import Path
import re
import unicodedata

TOKEN_RE = re.compile(r"[^\W_]+(?:\+\+|#)?", re.UNICODE)


def stem(word):
    if not word.isalpha() or len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("ing") and len(word) > 5:
        word = word[:-3]
        if len(word) > 2 and word[-1] == word[-2] and word[-1] not in "lsz":
            word = word[:-1]
    elif word.endswith("ed") and len(word) > 4:
        word = word[:-2]
        if len(word) > 2 and word[-1] == word[-2] and word[-1] not in "lsz":
            word = word[:-1]
    elif word.endswith(("ses", "xes", "zes", "ches", "shes")) and len(word) > 4:
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


class Preprocessor:
    def __init__(self):
        self.stopwords = frozenset(Path(__file__).with_name("stopwords.txt").read_text(encoding="utf-8").split())

    def process(self, text):
        """Return (ordered stems, stem -> readable surface form)."""
        words = TOKEN_RE.findall(unicodedata.normalize("NFKC", text).casefold())
        tokens, surfaces = [], {}
        for word in words:
            if word in self.stopwords or word.isdecimal():
                continue
            token = stem(word)
            if token in self.stopwords:
                continue
            tokens.append(token)
            surfaces.setdefault(token, word)
        return tokens, surfaces

    def tokenize(self, text):
        return self.process(text)[0]
