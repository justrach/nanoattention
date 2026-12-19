# NemoChonk Pure Firelang Checked Services Graduation Inventory

**Status**: ALL temporary `--system` primitives from Stage 3–4 have been **graduated into default checked Firelang** (`justrach/firelang`, branch `feat/checked-metal-runtime`). `build/nemochonk/nano-nemochonk` compiles in default checked mode (`firec`, **0 `--system` flag**, **0 `sys_*` calls**, **0 `rt*` raw intrinsics**).

## 1. CLI & Clock (`Cli`, `Clock`)
- `Cli.argc() -> u64` & `Cli.argStore(idx) -> storeH` (compiler-initialized at `cgMain`/`xMain` via `fire_sys_cli_init` when `Cli` capability is present).
- `Clock.ns() -> u64` (`CLOCK_MONOTONIC`).
- `Console.exit(code) -> u64` (`Console.Write`).

## 2. Console & Binary Dump Output (`Console.Write`, `Disk.Write`)
- `Console.writeStore(fd, h, off, len)` & `Console.writeView(fd, view)` — Z3-proved `fd = 1 || fd = 2`.
- `Disk.openWrite` / `Disk.writeStore` / `Disk.closeWrite` (`Disk.Write`) — handle-table streaming output (`--dump-logits`).

## 3. Read-Only Binary File & Zero-Copy Mmap (`Files.Read`)
- `Files.mmapOpen` / `Files.mmapLen` / `Files.mmapCopy` / `Files.mmapU64` / `Files.mmapClose` — overflow-safe bounds-checked `mmap` handles (`1..31`).
- `Files.readStore` — bounds-checked full read into a `Store` handle.

## 4. Hybrid Metal 3.2 + Metal 4.0 Handle Compute Runtime (`Metal`)
- `Metal.open` / `Metal.errorStore` / `Metal.loadLib(ctx, pathH, pathOff, pathLen, ver)` (**Z3-proved `ver = 3 || ver = 4`**)
- `Metal.pipeline` / `Metal.alloc` / `Metal.mmapBuf` / `Metal.zero` / `Metal.writeU32` / `Metal.writeU64` / `Metal.readU32`
- `Metal.upload` / `Metal.download`
- `Metal.setBuf(ctx, slot, buf, off)` (**Z3-proved `slot < 11`**)
- `Metal.setParam(ctx, idx, val)` (**Z3-proved `idx < 16`**)
- `Metal.dispatch` / `Metal.barrier` / `Metal.sync` / `Metal.stat` / `Metal.close`

## 5. Pure IEEE-754 Bit Helpers & Bounds-Checked Storage (`Store`)
- `Float.rsqrtU32Bits` & `Float.rsqrtProdBits` (cap `0`, pure deterministic math) + `Float.parseStoreBits` (`Store`).
- `Store.lit` (readonly deduplicated literal handles), `Store.alloc` / `Store.free` / `Store.len` / `Store.u8..setWord32` / `Store.copy` / `Store.cmp` / `Store.fromView` / `Store.cmpView` / `Store.copyView` — all bounds-checked and integer-overflow-guarded.
- `ncGreedyScan` & `ncMtpAcceptLoop` live directly in checked `fire/nemochonk/mtp.fire` over `Store` (removing `nc_fire_abi.c`, `nc_metal.h`, `nc_metal.m`).
