"""Download the five tokenizers the exp2 tests use, at pinned revisions (a few MB, no weights).

    python -m scripts.fetch_test_fixtures

Without them, tests/test_exp2.py and tests/test_chat.py skip its tokenizer-dependent tests: run pytest with -rs to see skips.
"""
from huggingface_hub import snapshot_download

FIXTURES = [
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    ("allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032"),
    ("allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84"),   # its chat template (addendum 9)
    # addendum 9: the pinned chat templates and read positions the provenance check compares against
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
]

if __name__ == "__main__":
    for repo, rev in FIXTURES:
        path = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.txt", "*.model", "merges.txt", "vocab.json"])
        print("cached", repo, rev[:8], "->", path)
