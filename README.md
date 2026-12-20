# build_llm_blog

Code for a from-scratch LLM build series: a byte-level BPE tokenizer first, then attention, the GPT model, pretraining and fine-tuning as those chapters land.

Everything here is plain Python on top of PyTorch, kept small enough to read in one sitting. The companion write-ups (in Chinese) explain the design decisions behind the code.

## Status

| Chapter | Directory | Status |
| --- | --- | --- |
| 1. Tokenizer | `Tokenizer/` | Done |
| 2. Attention | — | To be migrated |
| 3. GPT model | — | To be migrated |
| 4. Pretraining | — | Planned |
| 5. Fine-tuning | — | Planned |

## Layout

```
Tokenizer/
├── BasicTokenizer.py    # byte-level BPE over the whole text
├── RegexTokenizer.py    # byte-level BPE with GPT-2 style pre-splitting
├── main.py              # demo: train or load, encode, decode
├── Dataset.py           # sliding-window dataset for next-token prediction
├── test.py              # scratch script for testing regex patterns
├── download_dataset.py  # fetch a public-domain corpus
└── dataset/
    └── sample.txt       # tiny hand-written corpus
```

## Quickstart

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python Tokenizer/main.py        # from the repo root
cd Tokenizer && python main.py  # from the subdirectory
python -m Tokenizer.main        # as a module
```

`main.py` trains both tokenizers on `dataset/sample.txt`, prints the ids for a test string, decodes them back, and compares the result with `tiktoken`'s `cl100k_base`. The comparison downloads tiktoken's encoding on first use, so only that part needs network access — the tokenizers themselves run offline.

## Using a tokenizer

```python
from Tokenizer.BasicTokenizer import BasicTokenizer

tok = BasicTokenizer()
tok.train(open("Tokenizer/dataset/sample.txt", encoding="utf-8").read(), vocab_size=1000)
tok.save("tokenizer_basic.json")

ids = tok.encode("hello world")
tok.decode(ids)  # "hello world"
```

Every entry script puts the repo root on `sys.path` and imports through the `Tokenizer.` package, so the same command works from the repo root, from inside a chapter directory, or from anywhere else. Data and checkpoint paths are resolved relative to the script file, not the current directory.

`train` takes a merge count, not a vocabulary size: the final vocabulary is `256 + vocab_size`. A trained tokenizer is saved as plain JSON (the regex pattern plus a `[[pair, new_id], ...]` merge list), so loading one needs nothing but the standard library.

## How the tokenizer works

Byte-level BPE in three moves:

1. **Start from bytes.** `text.encode("utf-8")` turns any text into integers in `0..255`. Nothing can be out of vocabulary, because every character is some sequence of bytes.
2. **Count adjacent pairs.** Each round, scan the token sequence and count how often every neighbouring pair occurs. `zip(tokens, tokens[1:])` gives the windows; the counts are allowed to overlap.
3. **Merge the most frequent pair** into a new id starting at 256, then repeat. New ids increase monotonically, so an id also encodes *when* the merge happened.

Encoding replays the same merges, but it must pick the pair with the **smallest id** rather than the most frequent one. Training is ordered, and inference has to reproduce that order or the same sentence gets split differently than it was during training.

### Why two implementations

`BasicTokenizer` counts pairs across the entire text. As a result, merges drift across word boundaries (`'e '`), and digits, punctuation and prose all share one statistics pool.

`RegexTokenizer` pre-splits the text with GPT-2's pattern and runs BPE inside each chunk, so a token can never straddle a word, number or punctuation boundary. Both classes share the same three core methods; only the counting scope differs.

The cost is time: every merge rescans the whole corpus and every pair table is rebuilt from scratch, which is O(n²) in the number of merges. Production tokenizers keep the same algorithm but update counts incrementally with a priority queue.

## Corpus

`dataset/sample.txt` is a few hundred bytes — enough to watch the algorithm work, not enough to learn useful merges. For a real run, download a public-domain book:

```bash
python Tokenizer/download_dataset.py
```

Then point `TRAIN_DATASET` in `Tokenizer/main.py` at the downloaded file.

No copyrighted text is bundled with this repository.

## Roadmap

- [x] Byte-level BPE tokenizer (`BasicTokenizer`, `RegexTokenizer`, JSON save/load)
- [ ] Attention: single-head, causal, multi-head
- [ ] GPT model: transformer block, weight tying, sampling
- [ ] Pretraining loop: loss curve, checkpointing, text generation
- [ ] Fine-tuning: instruction data, LoRA, evaluation

## Acknowledgements

- [`minbpe`](https://github.com/karpathy/minbpe) and [`tiktoken`](https://github.com/openai/tiktoken) for the reference BPE implementations
- GPT-2's pre-splitting regex, which `RegexTokenizer` reuses verbatim

## License

MIT — see [LICENSE](LICENSE).
