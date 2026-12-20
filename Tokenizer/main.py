
import sys
from pathlib import Path

# 仓库根目录加入 sys.path，这样无论从仓库根还是 Tokenizer/ 下运行都能 import Tokenizer.*
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import tiktoken

from Tokenizer.BasicTokenizer import BasicTokenizer
from Tokenizer.RegexTokenizer import RegexTokenizer

_TOKENIZER_DIR = Path(__file__).resolve().parent
TRAIN_DATASET = _TOKENIZER_DIR / "dataset/sample.txt"
BASIC_JSON = _TOKENIZER_DIR / "tokenizer_basic.json"
REGEX_JSON = _TOKENIZER_DIR / "tokenizer_regex.json"

def read_file(filename):
    with open(filename, "r", encoding="utf-8") as f:
        content = f.read()
    return content

def tokenizer_test(tt):
    basic_json = BASIC_JSON
    regex_json = REGEX_JSON
    # read dataset file
    text = read_file(TRAIN_DATASET)

    iter_count = 10

    
    basic_tokenizer = BasicTokenizer()
    if Path(basic_json).is_file():
        basic_tokenizer.load(basic_json)
    else:
        basic_tokenizer.train(text, iter_count)
        basic_tokenizer.save(basic_json)

    regex_tokenizer = RegexTokenizer()
    if Path(regex_json).is_file():
        regex_tokenizer.load(regex_json)
    else:
        regex_tokenizer.train(text, iter_count)
        regex_tokenizer.save(regex_json)

    basic_ids = basic_tokenizer.encode(tt)
    regex_ids = regex_tokenizer.encode(tt)

    print(f"basic_tokens = {basic_ids}")
    print(f"regex_tokens = {regex_ids}")

    print(f"basic_text = {basic_tokenizer.decode(basic_ids)}")
    print(f"regex_text = {regex_tokenizer.decode(regex_ids)}")

    return regex_tokenizer
    

def test():
    enc = tiktoken.get_encoding("cl100k_base") # this is the GPT-4 tokenizer

    tt = "hello world!!!? (안녕하세요!) lol123 😉"
    ids = enc.encode("hello world!!!? (안녕하세요!) lol123 😉")
    print(f"tokens = {ids}")
    text = enc.decode(ids) # get the same text back
    print(f"text = {text}")

    tokenizer_test(tt)

def main():
    test()
    # test_basic_tokenizer()


if __name__ == "__main__":
    main()
