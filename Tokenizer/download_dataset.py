"""Download a public-domain book for training a bigger tokenizer.

dataset/sample.txt is only a few hundred bytes: enough to watch the algorithm
work, not enough to learn merges that are useful beyond the demo. This script
fetches Alice's Adventures in Wonderland from Project Gutenberg, which is in
the public domain.

    python Tokenizer/download_dataset.py
"""

import argparse
import urllib.request
from pathlib import Path

URL = "https://www.gutenberg.org/files/11/11-0.txt"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "dataset/train_data/alice.txt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=URL, help="source URL")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="destination file")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"downloading {args.url}")
    urllib.request.urlretrieve(args.url, output)
    print(f"saved to {output} ({output.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
