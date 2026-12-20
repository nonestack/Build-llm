import json
import re

class BasicTokenizer:
    def __init__(self):
        self.vocabList = {}
        self.pat = None

    def save(self, file_path):
        merges_list = [[list(k), v] for k, v in self.vocabList.items()]
        data = {
            "pattern": {} if self.pat is None else self.pat.pattern,
            "merges" : merges_list
        }

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, file_path):

        with open(file_path, 'r', encoding="utf-8") as f:
            data = json.load(f)

        pattern = data["pattern"]
        self.pat = None if pattern == {} else self._compile(pattern)
        self.vocabList = {tuple(k): v for k, v in data["merges"]}

    def _compile(self, pattern):
        # 子类可以换成支持 \p{L} 等语法的正则引擎
        return re.compile(pattern)
    
    def getStats(self, tokens, counts=None):
        counts = {} if counts is None else counts
        
        for pair in zip(tokens, tokens[1:]):
            counts[pair] = counts.get(pair, 0) + 1

        return counts

    def mergeTokens(self, tokens, pair, idx):
        newTokens = []
        i = 0

        while i < len(tokens):
            if tokens[i] == pair[0] and i + 1 < len(tokens) and tokens[i + 1] == pair[1]:
                newTokens.append(idx)
                i += 2
            else:
                newTokens.append(tokens[i])
                i += 1

        return newTokens
            
            
    def train(self, text, vocab_size=10):
        tokens = list(text.encode("utf-8"))
        curr_idx = 256

        for i in range(vocab_size):
            stats = self.getStats(tokens)

            if not stats:    # 相邻对已经全部合并，序列无法再压缩
                break

            most_frequent_pair = max(stats, key=stats.get)
            tokens = self.mergeTokens(tokens, most_frequent_pair, curr_idx)
            self.vocabList[most_frequent_pair] = curr_idx
            curr_idx += 1
            
    def encode(self, text):
        tokens = list(text.encode("utf-8"))

        while True:
            stats = self.getStats(tokens)
            
            pair = min(stats, key=lambda p: self.vocabList.get(p, float("inf")))

            if pair not in self.vocabList:
                break

            idx = self.vocabList[pair]
            tokens = self.mergeTokens(tokens, pair, idx)

        return tokens

        

    def decode(self, ids):
        vocab = {idx: bytes([idx]) for idx in range(256)}

        for (p0, p1), idx in self.vocabList.items():
            vocab[idx] = vocab[p0] + vocab[p1]

        tokens = b"".join(vocab[idx] for idx in ids)

        text = tokens.decode("utf-8", errors="replace")
        return text
