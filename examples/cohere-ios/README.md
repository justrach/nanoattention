# Cohere Transcribe 2.0 Nano on iPhone

This SwiftUI app runs Cohere Transcribe 2.0 Nano (14 languages + auto language detection, Apache-2.0) completely on-device on iPhone / iOS Simulator via Zig + Metal (`src/cohere/`).

Unlike earlier Zig 0.17 stdlib workarounds, `cohere` uses pure POSIX mapping + timing without `std.Io.Threaded`, so it compiles directly for `aarch64-ios` and `aarch64-ios-simulator`.

```sh
chmod +x examples/cohere-ios/prepare.sh
examples/cohere-ios/prepare.sh /path/to/cohere-transcribe-2.0-nano-q8 /path/to/clip.wav /tmp/CohereDemo
open /tmp/CohereDemo/CohereDemo.xcodeproj
```
