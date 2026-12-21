"""对冻结的已标注开发案例做本地检索。"""

import json
import unicodedata
from collections import defaultdict


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def bigrams(text):
    return {text[i:i + 2] for i in range(len(text) - 1)} or {text}


def signature(pair):
    first, second = sorted(normalize(text) for text in pair)
    return first, second


def features(pair_signature):
    left, right = map(bigrams, pair_signature)
    union = left | right
    return union, len(left & right) / len(union)


class CaseLibrary:
    def __init__(self, path):
        self.cases = []
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                label = row["target"]["label"]
                if type(label) is not int or label not in (0, 1):
                    raise ValueError("案例库标签必须为整数 0 或 1")
                pair = signature(row["text_pair"])
                terms, overlap = features(pair)
                self.cases.append((row["item_id"], label, row["text_pair"], pair, terms, overlap))

    def retrieve_similar(self, item_id, text_pair, mode):
        """每个标签各取一条，跳过同题以及调换顺序后的同句对。"""
        query = signature(text_pair)
        query_terms, query_overlap = features(query)
        topic_weight = {"topic": 0.85, "structure": 0.35}[mode]
        best = defaultdict(lambda: (-1, ""))
        examples = {}
        for case_id, label, pair, pair_key, terms, overlap in self.cases:
            if item_id == case_id or query[0] in pair_key or query[1] in pair_key:
                continue
            lexical = len(query_terms & terms) / len(query_terms | terms)
            structural = 1 - abs(query_overlap - overlap)
            score = topic_weight * lexical + (1 - topic_weight) * structural
            rank = (score, case_id)
            if rank > best[label]:
                best[label] = rank
                examples[label] = {
                    "case_id": case_id,
                    "label": label,
                    "text_pair": pair,
                    "topic_similarity": round(lexical, 4),
                    "overlap_similarity": round(structural, 4),
                    "score": round(score, 4),
                }
        return [examples[label] for label in sorted(examples)]
