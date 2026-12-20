"""Sparse NAFIRE01 end-to-end fixture. Requires an Apple Silicon Metal 4 host."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def model(path):
    d, kv, f = 3072, 512, 7680
    sizes = (
        [8192 * d]
        + 32 * [d, d * d, kv * d, kv * d, d * d, d, f * d, f * d, d * f]
        + [d]
    )
    # Omitted ranges are sparse holes and read back as zero.
    size = 2 * (48 + 8 * len(sizes) + sum(sizes))
    header = struct.pack("<8s295Q", b"NAFIRE01", 290, 1, 1, 0, size, *sizes)
    one = struct.pack("<H", 0x3F80)
    with path.open("xb") as stream:
        stream.write(header)
        stream.seek(size - len(header))
        stream.write(header)
        offset = len(header)
        for i, n in enumerate(sizes):
            if n == d:
                stream.seek(offset)
                stream.write(one * d)
            elif i == 0:
                # Tokens 3 and 6 tie. Token 2 checks EOS.
                for token, col in ((3, 0), (4, 1), (5, 2), (6, 0), (2, 3)):
                    stream.seek(offset + 2 * (token * d + col))
                    stream.write(one)
            elif i == 4:
                # First block, second KV head. Uniform attention (Q and K zero)
                # lets a 4 earlier in the prompt change the output at a later 3.
                stream.seek(offset + 2 * (128 * d + 1))
                stream.write(one)
            elif i == 5:
                # Query head six is the first sharing KV head one.
                stream.seek(offset + 2 * (2 * d + 6 * 128))
                stream.write(one)
            offset += 2 * n


def run(build):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        weights = path / "sparse.naf"
        prompts = path / "prompts.bin"
        model(weights)
        ids = [0] * (32 + 32 * 512)
        for i, tokens in [(0, [3]), (1, [4, 3]), (2, [2]), (3, [6]), (31, [4, 3, 3])]:
            ids[i] = len(tokens)
            start = 32 + 512 * i
            ids[start : start + len(tokens)] = tokens
        prompts.write_bytes(struct.pack("<16416I", *ids))
        cmd = [build / "fire-decode", build / "decode.metal", weights, prompts, "3"]
        output = subprocess.check_output(cmd, text=True)
        rows = output.splitlines()
        assert rows[:-1] == [
            "completion\t0\t3\t3\t3",
            "completion\t1\t5\t5\t5",
            "completion\t2\t2",
            "completion\t3\t3\t3\t3",
            "completion\t31\t5\t5\t5",
        ], output
        p = rows[-1].split("\t")
        assert p[:5] == ["profile", "5", "8", "13", "3"], output
        assert int(p[5]) == int(p[7]) + int(p[8]) > 0
        print(output, end="")
        # Verify that bad IDs, oversized prompts, and a missing footer
        # fail before generation.
        for bad_id, length in [(8192, 1), (3, 510)]:
            ids[32], ids[0] = bad_id, length
            prompts.write_bytes(struct.pack("<16416I", *ids))
            assert subprocess.run(cmd, capture_output=True).returncode != 0
        ids[0] = 1
        prompts.write_bytes(struct.pack("<16416I", *ids))
        with weights.open("r+b") as stream:
            stream.truncate(weights.stat().st_size - 1)
        assert subprocess.run(cmd, capture_output=True).returncode != 0


if __name__ == "__main__":
    run(Path(sys.argv[1]))
