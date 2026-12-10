#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    echo "Usage: $0 CHECKPOINT_DIR CLIP.wav NEW_PROJECT_DIR" >&2
    exit 2
fi
demo="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$demo/../.." && pwd)"
checkpoint="$1"
clip="$2"
dest="$3"
for f in "$checkpoint/config.json" "$checkpoint/model.safetensors" "$clip"; do
    [[ -f "$f" ]] || { echo "Missing file: $f" >&2; exit 1; }
done
[[ "$clip" == *.wav ]] || { echo "Expected a .wav input." >&2; exit 1; }
command -v xcodegen >/dev/null
mkdir "$dest"
dest="$(cd "$dest" && pwd)"
mkdir -p "$dest/audio" "$dest/checkpoint"
cp "$demo/Demo.swift" "$demo/project.yml" "$dest/"
cp "$clip" "$dest/audio/"
for f in config.json model.safetensors; do
    cp -c "$checkpoint/$f" "$dest/checkpoint/$f" || cp "$checkpoint/$f" "$dest/checkpoint/$f"
done
for f in tokenizer.json alignment_tokenizer.json; do
    if [[ -f "$checkpoint/$f" ]]; then
        cp -c "$checkpoint/$f" "$dest/checkpoint/$f" || cp "$checkpoint/$f" "$dest/checkpoint/$f"
    fi
done

scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT

for platform in iphoneos iphonesimulator; do
    sdk="$(xcrun --sdk "$platform" --show-sdk-path)"
    suffix=""
    [[ "$platform" != iphonesimulator ]] || suffix="-simulator"
    out="$dest/lib/$platform"
    mkdir -p "$out"
    zig build-obj -lc -O ReleaseFast \
        -target "aarch64-ios.18.0$suffix" \
        --dep cohere --dep weights -Mroot="$demo/bridge.zig" \
        --dep weights --dep wav -Mcohere="$root/src/cohere/asr.zig" \
        -Mwav="$root/src/parakeet/wav.zig" \
        -Mweights="$root/src/weights.zig" \
        "-femit-bin=$scratch/asr.o" -framework Metal -framework Accelerate -F "$sdk/System/Library/Frameworks" -L "$sdk/usr/lib"
    xcrun --sdk "$platform" clang -target "arm64-apple-ios18.0$suffix" -isysroot "$sdk" \
        -fno-objc-arc -O2 -c "$root/src/metal.m" -o "$scratch/metal.o"
    xcrun --sdk "$platform" clang -target "arm64-apple-ios18.0$suffix" -isysroot "$sdk" \
        -fno-objc-arc -O2 -c "$root/src/image.m" -o "$scratch/image.o"
    xcrun libtool -static -o "$out/libCohereAsr.a" "$scratch/asr.o" "$scratch/metal.o" "$scratch/image.o"
done
(cd "$dest" && xcodegen generate)
echo "Open $dest/CohereDemo.xcodeproj"
