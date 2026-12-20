import regex as re
from Tokenizer.BasicTokenizer import BasicTokenizer

class RegexTokenizer(BasicTokenizer):
    def __init__(self, pattern = None):
        super().__init__()
        if pattern == None:
            self.pat = re.compile(r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+""")
        else:
            self.pat = re.compile(pattern)

    def _compile(self, pattern):
        # 用 regex 而不是标准库 re，才支持 \p{L} 这类写法
        return re.compile(pattern)

    def train(self, text, vocab_size=10):
        text_chunks = self.pat.findall(text)

        token_chunks = [list(chunk.encode("utf-8")) for chunk in text_chunks]

        curr_idx = 256

        for i in range(vocab_size):
            stats = {}
            for chunks_ids in token_chunks:
                self.getStats(chunks_ids, stats)

            if not stats:    # 所有块都已合并成单个 token
                break

            most_frequent_pair = max(stats, key=stats.get)

            for j in range(len(token_chunks)):
                token_chunks[j] = self.mergeTokens(token_chunks[j], most_frequent_pair, curr_idx)

            self.vocabList[most_frequent_pair] = curr_idx
            curr_idx += 1


    def encode(self, text):
        text_chunks = self.pat.findall(text)

        ids_chunks = [list(chunk.encode("utf-8")) for chunk in text_chunks]

        final_ids = []
        for i in range(len(ids_chunks)):
            while True:
                stats = self.getStats(ids_chunks[i])

                if not stats:    # 块已经合并成单个 token
                    break

                pair = min(stats, key=lambda p: self.vocabList.get(p, float("inf")))

                if pair not in self.vocabList:
                    break

                idx = self.vocabList[pair]
                ids_chunks[i] = self.mergeTokens(ids_chunks[i], pair, idx)

            final_ids.extend(ids_chunks[i])
        return final_ids


    def decode(self, ids):
        return super().decode(ids)
