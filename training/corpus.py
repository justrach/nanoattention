"""Build a byte-level BPE and uint16 training streams from public CPython sources.

The only input is the pinned official source release. Nothing in it is executed.
Run with python -m training.corpus from the workspace root.
"""

import hashlib
import json
import os
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path.cwd()
OUT = ROOT / "runs/corpus"
MODEL = ROOT / "models/scratch"
SOURCE = "Python-3.14.2"
ARCHIVE = OUT / (SOURCE + ".tar.xz")
URL = "https://www.python.org/ftp/python/3.14.2/" + ARCHIVE.name
SHA256 = "ce543ab854bc256b61b71e9b27f831ffd1bfd60a479d639f8be7f9757cf573e9"
SPECIALS = ["<pad>", "<bos>", "<eos>", "<answer>"]
VOCAB = 8192


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch():
    if not ARCHIVE.exists():
        with urllib.request.urlopen(URL, timeout=120) as stream:
            data = stream.read()
        if sha(data) != SHA256:
            raise RuntimeError("Unexpected CPython download")
        ARCHIVE.write_bytes(data)
    if sha(ARCHIVE.read_bytes()) != SHA256:
        raise RuntimeError(f"Invalid cached archive at {ARCHIVE}")


def read_sources():
    """Deduplicate whole files and split by content before tokenizer training."""
    rows = {}
    with tarfile.open(ARCHIVE, mode="r|xz") as archive:
        for entry in archive:
            if not entry.isfile() or not entry.name.startswith(SOURCE + "/"):
                continue
            name = entry.name[len(SOURCE) + 1 :]
            if name == "LICENSE":
                (OUT / "LICENSE.cpython").write_bytes(archive.extractfile(entry).read())
                continue
            if not name.startswith(("Lib/", "Tools/")) or not name.endswith(".py"):
                continue
            if any(x in name.lower() for x in ("bench", "pydoc_data/", "vendor", "third_party")):
                continue
            try:
                text = archive.extractfile(entry).read().decode("utf-8-sig")
            except UnicodeDecodeError:
                continue
            if not text.strip() or any(mark in text for mark in SPECIALS):
                continue
            if any(x in text.lower() for x in ("mbpp", "humaneval", "human_eval")):
                continue
            text = text.rstrip("\n") + "\n"
            rows.setdefault(sha(text.encode()), (name, text))
    splits = {"train": [], "val": []}
    for digest, (name, text) in sorted(rows.items()):
        split = "val" if int(digest, 16) % 50 == 0 else "train"
        splits[split].append((name, digest, text))
    return splits


def train_tokenizer(rows):
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=SPECIALS,
        show_progress=False,
    )
    t.train_from_iterator((text for _, _, text in rows), trainer, length=len(rows))
    assert t.get_vocab_size() == VOCAB
    assert [t.token_to_id(s) for s in SPECIALS] == [0, 1, 2, 3]
    return t


def pack(tokenizer, split, rows):
    dest = OUT / (split + ".bin")
    files = []
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        for start in range(0, len(rows), 32):
            batch = rows[start : start + 32]
            encoded = tokenizer.encode_batch([text for _, _, text in batch])
            for (name, digest, text), enc in zip(batch, encoded, strict=True):
                ids = enc.ids
                if min(ids) < len(SPECIALS) or tokenizer.decode(ids) != text:
                    raise ValueError(f"Bad tokenization for {name}")
                files.append(
                    {
                        "name": name,
                        "sha256": digest,
                        "offset": f.tell() // 2,
                        "tokens": len(ids) + 2,
                    }
                )
                np.asarray([1, *ids, 2], dtype="<u2").tofile(f)
    os.replace(tmp, dest)
    (OUT / (split + ".files.json")).write_text(json.dumps(files, indent=2) + "\n")
    return {
        "files": len(files),
        "tokens": dest.stat().st_size // 2,
        "sha256": sha(dest.read_bytes()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL.mkdir(parents=True, exist_ok=True)
    fetch()
    splits = read_sources()
    tokenizer = train_tokenizer(splits["train"])
    path = MODEL / "tokenizer.json"
    tokenizer.save(str(path))
    meta = {
        "url": URL,
        "archive_sha256": SHA256,
        "license": "LICENSE.cpython",
        "source": "CPython Lib and Tools Python files, including unit tests. UTF-8 BOM removed, trailing newlines normalized. See corpus.py for filters.",
        "format": "flat uint16 little-endian, BOS + newline-terminated source + EOS per file",
        "split": "val if normalized file SHA-256 modulo 50 equals 0, else train. Exact file duplicates removed.",
        "tokenizer": {
            "version": tokenizers.__version__,
            "name": "byte-level BPE",
            "fit": "train only",
            "vocab": VOCAB,
            "specials": dict(zip(SPECIALS, range(4))),
            "sha256": sha(path.read_bytes()),
        },
        **{split: pack(tokenizer, split, rows) for split, rows in splits.items()},
    }
    (OUT / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
