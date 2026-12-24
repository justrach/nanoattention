"""Reproduce the eight-token modular-addition training and control streams.

Only the numeral and punctuation IDs are needed from the coding tokenizer.
Each row is (a+b)%67<answer> with the target at the delimiter.
"""

import argparse
from itertools import combinations_with_replacement
from pathlib import Path
from random import Random
import struct

P = 67
SEED = 43
IDS = [
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    702,
    953,
    681,
    1743,
    1406,
    1545,
    1378,
    2032,
    2016,
    1644,
    978,
    2512,
    956,
    1935,
    1634,
    804,
    2660,
    2825,
    4022,
    2031,
    1567,
    2678,
    1067,
    2012,
    996,
    2831,
    2543,
    3638,
    4240,
    2941,
    2617,
    4631,
    1366,
    4929,
    2063,
    3075,
    5223,
    4919,
    4820,
    5990,
    2654,
    6014,
    6054,
    5413,
    4094,
    2424,
    1182,
    4812,
    5924,
    5150,
    2891,
    4771,
    6069,
    4360,
    1027,
    2017,
    3332,
]


def splits(seed=SEED, epoch=0):
    """Split before orienting pairs so a reversed example cannot leak."""
    if epoch < 0:
        raise ValueError("Expected a nonnegative epoch")
    buckets = [[] for _ in range(P)]
    for a, b in combinations_with_replacement(range(P), 2):
        buckets[(a + b) % P].append((a, b))
    sampler = Random(f"split/{seed}")
    orientation = Random(f"orientation/{seed}")
    # Each label has 34 unordered pairs, exactly one with a == b.
    train_diagonals = set(sampler.sample(range(P), P // 2))
    train, dev, probe = [], [], []
    for label, pairs in enumerate(buckets):
        diagonal = next(pair for pair in pairs if pair[0] == pair[1])
        pairs.remove(diagonal)
        sampler.shuffle(pairs)
        pairs.insert(0 if label in train_diagonals else len(pairs), diagonal)
        oriented = [
            pair if orientation.getrandbits(1) else pair[::-1] for pair in pairs
        ]
        train.extend(oriented[:17])
        dev.extend(oriented[17:])
        probe.extend(sampler.sample(oriented[:17], 3))

    # Cycling one shuffled list through another permutation changes every slot
    # between consecutive generated epochs, while preserving pair orientation.
    Random(f"train/{seed}").shuffle(train)
    order = list(range(len(train)))
    Random(f"slots/{seed}").shuffle(order)
    train = [train[(i + epoch) % len(train)] for i in order]
    Random(f"dev/{seed}").shuffle(dev)
    Random(f"probe/{seed}").shuffle(probe)
    return {
        "train": train,
        "dev": dev,
        "probe": probe,
        "train-reversed": [(b, a) for a, b in train],
        "dev-reversed": [(b, a) for a, b in dev],
    }


def pack(pairs, shuffle=False):
    y = [IDS[(a + b) % P] for a, b in pairs]
    if shuffle:
        Random(8803).shuffle(y)
    data = bytearray()
    for (a, b), label in zip(pairs, y, strict=True):
        for x in (11, IDS[a], 14, IDS[b], 12, 8, 4016):
            data.extend(struct.pack("<HH", x, 65535))
        data.extend(struct.pack("<HH", 3, label))
    data.extend(struct.pack("<HH", 0, 65535) * ((-len(pairs) % 128) * 8))
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument(
        "--seed", type=int, default=SEED,
        help="Choose the split, operand orientation and row order (default 43).",
    )
    args = cli.parse_args()
    streams = splits(args.seed)
    keys = {tuple(sorted(p)) for name in ("train", "dev") for p in streams[name]}
    assert len(keys) == 2278 and len(streams["train"]) == len(streams["dev"]) == 1139
    args.directory.mkdir(parents=True, exist_ok=False)
    for name, pairs in streams.items():
        (args.directory / (name + ".bin")).write_bytes(pack(pairs))
    (args.directory / "random.bin").write_bytes(pack(streams["train"], shuffle=True))


if __name__ == "__main__":
    main()
