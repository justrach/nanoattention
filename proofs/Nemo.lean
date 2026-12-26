import Std

/-!
Standalone integer and bit-level formal certificates for Mistral 5 / NemoChonk
GPU kernel and speculative-decoding invariants:

1. Zero-replay GDP snapshot & conv-ring rollback soundness
   (`src/mega/nemo_gdp_prefill.zig`, `src/mega/nemo_gdp_wy.metal`,
   `docs/nemo-scouts/m4-mtp-spec.md` §3).
2. 16-bit IEEE-754 BF16 radix ascending key soundness
   (`nemo_bf16_asc_key` in `src/mega/nemo_dsa.metal`).
3. MXFP4 E8M0 fast exponent shift `(e + 2) << 23` exact guard threshold
   (`src/mega/nemo_mpp_moe.metal`) and grouped MoE tile upper bound
   (`mk_nemo_moe_sort_setup` in `src/mega/nemo_moe_prefill.metal`).
4. Adaptive MTP depth controller invariants (`docs/nemo-scouts/m4-mtp-spec.md` §4),
   Apple G17D NAX `fcol = 2 * fn` K-bijection (`src/mega/nemo_mpp_dsa.metal`,
   `src/mega/nemo_mpp_moe.metal`, `src/mega/nemo_mpp_linear.metal`), and exact
   W8A8 `q8_a8` signed centering identity (`w ^ 0x80808080u` + `128 * ra`).

These are mathematical specification proofs over `Nat`, `Int`, `BitVec 16`, and
`List`. No floating-point rounding, GPU memory model, Metal compiler, or
performance claim is made here. Zero `sorry`, zero custom axioms, zero
`native_decide`.
-/
namespace Nemo

/-! ## 1. Zero-Replay GDP Snapshot & Conv-Ring Rollback Soundness -/

/-- Kept token count for a verify block `[next_main, d_0, ..., d_{T-2}]`.
Because `next_main` is always confirmed, `accepted ≥ 0` implies `nKeep ≥ 1`. -/
def nKeep (accepted : Nat) : Nat := accepted + 1

/-- Committed context position after keeping `nKeep accepted` rows. -/
def newPos (pos accepted : Nat) : Nat := pos + nKeep accepted

/-- Rejected tail length trimmed from KV / indexer caches. -/
def trimCount (T accepted : Nat) : Nat := T - nKeep accepted

/-- Circular conv-ring slot for absolute chronological position `q`. -/
def ringSlot (cap q : Nat) : Nat := q % cap

/-- Point-update a functional model of a circular ring buffer. -/
def writeRing {α : Type} (ring : Nat → α) (slot : Nat) (val : α) : Nat → α :=
  fun idx => if idx = slot then val else ring idx

/-- Write `count` consecutive chronological tokens `pos, ..., pos + count - 1`
into `ring` modulo `cap` (matching `nemo_gdp_prefill.zig` when `state_hist != null`). -/
def writeBlock {α : Type} (ring : Nat → α) (cap pos : Nat) (tok : Nat → α) :
    Nat → (Nat → α)
  | 0 => ring
  | r + 1 => writeRing (writeBlock ring cap pos tok r) (ringSlot cap (pos + r)) (tok (pos + r))

/-- Core modular separation lemma: two strictly ordered positions less than
`cap` apart cannot share a slot modulo `cap`. -/
theorem mod_ne_of_lt_diff_lt (cap a b : Nat) (hlo : a < b) (hhi : b - a < cap) :
    a % cap ≠ b % cap := by
  intro heq
  have ha := Nat.div_add_mod a cap
  have hb := Nat.div_add_mod b cap
  have hq : a / cap < b / cap := by
    by_cases h : a / cap < b / cap
    · exact h
    · exfalso
      have hge : b / cap ≤ a / cap := Nat.not_lt.mp h
      have hmul : cap * (b / cap) ≤ cap * (a / cap) := Nat.mul_le_mul_left cap hge
      omega
  have hstep : a / cap + 1 ≤ b / cap := by omega
  have hmul : cap * (a / cap + 1) ≤ cap * (b / cap) := Nat.mul_le_mul_left cap hstep
  rw [Nat.mul_add, Nat.mul_one] at hmul
  omega

/-- Verify-block index bounds: `1 ≤ nKeep ≤ T` and `nKeep - 1 < T`, ruling out
the Python `-1` wraparound bug in `state_hist[:, n_keep - 1]`. -/
theorem verify_nkeep_bounds (T accepted : Nat) (hT1 : 1 ≤ T) (_hT8 : T ≤ 8)
    (hacc : accepted ≤ T - 1) :
    1 ≤ nKeep accepted ∧
    nKeep accepted ≤ T ∧
    nKeep accepted - 1 = accepted ∧
    nKeep accepted - 1 < T ∧
    (0 : Int) ≤ (nKeep accepted : Int) - 1 := by
  unfold nKeep
  omega

/-- By contrast, `n_keep = 0` underflows to `-1` in signed indexing. -/
theorem zero_nkeep_wraps_negative : ((0 : Nat) : Int) - 1 = -1 := by
  omega

/-- Position conservation and strict forward progress across verification rollback. -/
theorem verify_pos_conservation (pos T accepted : Nat) (hT1 : 1 ≤ T) (_hT8 : T ≤ 8)
    (hacc : accepted ≤ T - 1) :
    newPos pos accepted + trimCount T accepted = pos + T ∧
    pos < newPos pos accepted ∧
    newPos pos accepted ≤ pos + T ∧
    (trimCount T accepted = 0 ↔ accepted = T - 1) := by
  unfold newPos trimCount nKeep
  omega

/-- `conv_input[n_keep : n_keep + horizon]` stays strictly inside the
`horizon + T` snapshot buffer for every valid rollback. -/
theorem conv_snapshot_slice_bounds (horizon T accepted : Nat) (hT1 : 1 ≤ T)
    (hacc : accepted ≤ T - 1) :
    nKeep accepted + horizon ≤ horizon + T := by
  unfold nKeep
  omega

/-- No write in the verify block `pos + r` (`r < T`) collides modulo `cap` with
any pre-block horizon slot `q` (`pos - horizon ≤ q < pos`) when `cap ≥ horizon + T`. -/
theorem ring_preblock_disjoint_from_block (cap horizon pos T q r : Nat)
    (hcap : horizon + T ≤ cap)
    (hq_lo : pos ≤ q + horizon) (hq_hi : q < pos)
    (hr : r < T) :
    ringSlot cap q ≠ ringSlot cap (pos + r) := by
  unfold ringSlot
  exact mod_ne_of_lt_diff_lt cap q (pos + r) (by omega) (by omega)

/-- Zero-copy rollback slot disjointness: every chronological slot `q` needed by
the next step at `newPos pos accepted` (`q ∈ [newPos - horizon, newPos - 1]`)
is strictly distinct modulo `cap` from every rejected tail write `pos + r`
(`nKeep accepted ≤ r < T`) whenever `cap ≥ horizon + T`. -/
theorem ring_rollback_disjoint (cap horizon pos T accepted q r : Nat)
    (_hT1 : 1 ≤ T) (_hacc : accepted ≤ T - 1)
    (hcap : horizon + T ≤ cap)
    (hq_lo : newPos pos accepted ≤ q + horizon) (hq_hi : q < newPos pos accepted)
    (hr_lo : nKeep accepted ≤ r) (hr_hi : r < T) :
    ringSlot cap q ≠ ringSlot cap (pos + r) := by
  unfold newPos nKeep at hq_lo hq_hi
  unfold nKeep at hr_lo
  unfold ringSlot
  exact mod_ne_of_lt_diff_lt cap q (pos + r) (by omega) (by omega)

/-- Explicit subtraction form of `ring_rollback_disjoint` when `horizon ≤ newPos`. -/
theorem ring_rollback_disjoint_interval (cap horizon pos T accepted q r : Nat)
    (hT1 : 1 ≤ T) (hacc : accepted ≤ T - 1)
    (hcap : horizon + T ≤ cap)
    (hpos : horizon ≤ newPos pos accepted)
    (hq_lo : newPos pos accepted - horizon ≤ q) (hq_hi : q ≤ newPos pos accepted - 1)
    (hr_lo : nKeep accepted ≤ r) (hr_hi : r < T) :
    ringSlot cap q ≠ ringSlot cap (pos + r) := by
  have h1 : 1 ≤ newPos pos accepted := by unfold newPos nKeep; omega
  exact ring_rollback_disjoint cap horizon pos T accepted q r hT1 hacc hcap
    (by omega) (by omega) hr_lo hr_hi

/-- Writing `k` rows of a block never modifies a slot distinct from all `pos + r` (`r < k`). -/
theorem writeBlock_preserves_disjoint {α : Type} (ring : Nat → α) (cap pos : Nat)
    (tok : Nat → α) (k slot : Nat)
    (hdisj : ∀ r, r < k → slot ≠ ringSlot cap (pos + r)) :
    writeBlock ring cap pos tok k slot = ring slot := by
  induction k with
  | zero => rfl
  | succ k ih =>
      simp only [writeBlock, writeRing]
      have hne : slot ≠ ringSlot cap (pos + k) := hdisj k (by omega)
      simp only [hne, ↓reduceIte]
      exact ih (fun r hr => hdisj r (by omega))

/-- Every row `pos + r` written during `writeBlock ... count` (`count ≤ cap`)
remains intact at `ringSlot cap (pos + r)` after the entire block finishes. -/
theorem writeBlock_reads_written {α : Type} (ring : Nat → α) (cap pos : Nat)
    (tok : Nat → α) (count r : Nat) (hcount : count ≤ cap) (hr : r < count) :
    writeBlock ring cap pos tok count (ringSlot cap (pos + r)) = tok (pos + r) := by
  induction count with
  | zero => omega
  | succ count ih =>
      simp only [writeBlock, writeRing]
      by_cases hlast : r = count
      · subst r
        simp
      · have hlt : r < count := by omega
        have hne : ringSlot cap (pos + r) ≠ ringSlot cap (pos + count) := by
          unfold ringSlot
          exact mod_ne_of_lt_diff_lt cap (pos + r) (pos + count) (by omega) (by omega)
        simp only [hne, ↓reduceIte]
        exact ih (by omega) hlt

/-- Full zero-copy conv-ring rollback soundness theorem:
if `ring` initially held chronological tokens on the pre-block horizon
`[pos - horizon, pos - 1]` and `cap ≥ horizon + T`, then after recording all `T`
verify rows into `ring` (`writeBlock ring cap pos tok T`), every slot `q` needed
by the next step at `newPos pos accepted` (`q ∈ [newPos - horizon, newPos - 1]`):
1. is strictly distinct modulo `cap` from every rejected tail write `pos + r`, and
2. still holds the exact chronological token `tok q`. -/
theorem conv_ring_zero_copy_rollback_sound {α : Type}
    (ring : Nat → α) (tok : Nat → α) (cap horizon pos T accepted q : Nat)
    (hT1 : 1 ≤ T) (_hT8 : T ≤ 8) (hacc : accepted ≤ T - 1)
    (hcap : horizon + T ≤ cap)
    (hpre : ∀ p, pos ≤ p + horizon → p < pos → ring (ringSlot cap p) = tok p)
    (hq_lo : newPos pos accepted ≤ q + horizon) (hq_hi : q < newPos pos accepted) :
    (∀ r, nKeep accepted ≤ r → r < T → ringSlot cap q ≠ ringSlot cap (pos + r)) ∧
    writeBlock ring cap pos tok T (ringSlot cap q) = tok q := by
  refine ⟨fun r hr_lo hr_hi =>
    ring_rollback_disjoint cap horizon pos T accepted q r hT1 hacc hcap hq_lo hq_hi hr_lo hr_hi, ?_⟩
  by_cases hprev : q < pos
  · have hp_lo : pos ≤ q + horizon := by unfold newPos nKeep at hq_lo; omega
    have hpres := writeBlock_preserves_disjoint ring cap pos tok T (ringSlot cap q)
      (fun r hr => ring_preblock_disjoint_from_block cap horizon pos T q r hcap hp_lo hprev hr)
    rw [hpres]
    exact hpre q hp_lo hprev
  · have hge : pos ≤ q := Nat.not_lt.mp hprev
    have hr_lt : q - pos < T := by unfold newPos nKeep at hq_hi; omega
    have heq : pos + (q - pos) = q := by omega
    have hwr := writeBlock_reads_written ring cap pos tok T (q - pos) (by omega) hr_lt
    simpa only [heq] using hwr

/-- Mistral 5 concrete GDP instantiation: `taps = 4` (`horizon = 3`), `1 ≤ T ≤ 8`,
so `cap ≥ 11` suffices for zero-copy rollback across every verify block. -/
theorem nemo_gdp_cap_11_sound {α : Type}
    (ring : Nat → α) (tok : Nat → α) (cap pos T accepted q : Nat)
    (hT1 : 1 ≤ T) (hT8 : T ≤ 8) (hacc : accepted ≤ T - 1)
    (hcap : 11 ≤ cap)
    (hpre : ∀ p, pos ≤ p + 3 → p < pos → ring (ringSlot cap p) = tok p)
    (hq_lo : newPos pos accepted ≤ q + 3) (hq_hi : q < newPos pos accepted) :
    (∀ r, nKeep accepted ≤ r → r < T → ringSlot cap q ≠ ringSlot cap (pos + r)) ∧
    writeBlock ring cap pos tok T (ringSlot cap q) = tok q :=
  conv_ring_zero_copy_rollback_sound ring tok cap 3 pos T accepted q
    hT1 hT8 hacc (by omega) hpre hq_lo hq_hi


/-! ## 2. 16-Bit BF16 Radix Ascending Key (`nemo_bf16_asc_key`) Soundness -/

/-- IEEE-754 BF16 NaN predicate matching `nemo_dsa.metal`. -/
def isBf16NaN (b : Nat) : Bool :=
  (b &&& 0x7F80 == 0x7F80) && (b &&& 0x007F != 0)

/-- Ascending 16-bit radix key matching `nemo_bf16_asc_key` in `src/mega/nemo_dsa.metal`. -/
def bf16AscKey (b : Nat) : Nat :=
  if isBf16NaN b then 0
  else
    let c := if b == 0x8000 then 0x0000 else b
    if c &&& 0x8000 != 0 then 65535 - c else c + 0x8000

/-- Direct `BitVec 16` transcription of `nemo_bf16_asc_key` in `src/mega/nemo_dsa.metal`. -/
def bf16AscKeyMetal (b : BitVec 16) : Nat :=
  if (b &&& 0x7F80#16) == 0x7F80#16 && (b &&& 0x007F#16) != 0x0000#16 then 0
  else
    let c : BitVec 16 := if b == 0x8000#16 then 0x0000#16 else b
    if (c &&& 0x8000#16) != 0x0000#16 then (~~~c).toNat else (c ||| 0x8000#16).toNat

private theorem and_0x007F_eq_mod (b : Nat) : b &&& 0x007F = b % 128 := by
  simpa using Nat.and_two_pow_sub_one_eq_mod b 7

private theorem and_0x7F80_eq_div_mod (b : Nat) :
    b &&& 0x7F80 = ((b / 128) % 256) * 128 := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_and]
  have hmul : ((b / 128) % 256) * 128 = ((b / 128) % 2 ^ 8) <<< 7 := by
    rw [Nat.shiftLeft_eq]
  rw [hmul, Nat.testBit_shiftLeft]
  by_cases hi : i < 7
  · have hm : Nat.testBit 0x7F80 i = false := by
      have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 := by omega
      rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
    have hge : ¬ (7 ≤ i) := by omega
    simp [hm, decide_eq_false hge]
  · have hge : 7 ≤ i := Nat.not_lt.mp hi
    by_cases hi2 : i < 15
    · have hm : Nat.testBit 0x7F80 i = true := by
        have : i = 7 ∨ i = 8 ∨ i = 9 ∨ i = 10 ∨ i = 11 ∨ i = 12 ∨ i = 13 ∨ i = 14 := by omega
        rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
      have hdiv : b / 128 = b >>> 7 := by
        rw [Nat.shiftRight_eq_div_pow]
      rw [hm, Bool.and_true, decide_eq_true hge, Bool.true_and,
          Nat.testBit_mod_two_pow, hdiv, Nat.testBit_shiftRight]
      have hlt : i - 7 < 8 := by omega
      rw [decide_eq_true hlt, Bool.true_and]
      congr 1
      omega
    · have hge15 : 15 ≤ i := Nat.not_lt.mp hi2
      have hm : Nat.testBit 0x7F80 i = false := by
        apply Nat.testBit_lt_two_pow
        have hpow : 2 ^ 15 ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) hge15
        omega
      have hlt8 : ¬ (i - 7 < 8) := by omega
      rw [hm, Bool.and_false, decide_eq_true hge, Bool.true_and,
          Nat.testBit_mod_two_pow, decide_eq_false hlt8, Bool.false_and]

private theorem and_0x8000_eq_bit15 (b : Nat) (hb : b < 65536) :
    b &&& 0x8000 = if b < 0x8000 then 0 else 0x8000 := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_and]
  by_cases hi : i = 15
  · subst i
    have hbit : Nat.testBit 0x8000 15 = true := by decide
    rw [hbit, Bool.and_true]
    split
    · next hlt =>
      have hzero : Nat.testBit 0 15 = false := by decide
      rw [hzero]
      exact Nat.testBit_lt_two_pow (by omega)
    · next hge =>
      rw [hbit, Nat.testBit_eq_decide_div_mod_eq]
      have hdiv : b / 2 ^ 15 = 1 := by omega
      rw [hdiv]
      decide
  · have hmask : Nat.testBit 0x8000 i = false := by
      have : 0x8000 = 2 ^ 15 := by decide
      rw [this, Nat.testBit_two_pow]
      exact decide_eq_false (Ne.symm hi)
    rw [hmask, Bool.and_false]
    split
    · simp
    · exact hmask.symm

private theorem or_0x8000_eq_add (b : Nat) (hb : b < 0x8000) :
    b ||| 0x8000 = b + 0x8000 := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or]
  have hadd : b + 0x8000 = 0x8000 + b := Nat.add_comm b 0x8000
  rw [hadd]
  by_cases hi : i < 15
  · have hbit : Nat.testBit 0x8000 i = false := by
      have : 0x8000 = 2 ^ 15 := by decide
      rw [this, Nat.testBit_two_pow]
      exact decide_eq_false (by omega)
    rw [hbit, Bool.or_false]
    simp only [Nat.testBit_eq_decide_div_mod_eq]
    have hpow : 2 ^ (i + 1) ≤ 2 ^ 15 := Nat.pow_le_pow_right (by decide) (by omega)
    have hdiv : 2 ^ 15 = 2 ^ (i + 1) * 2 ^ (14 - i) := by
      rw [← Nat.pow_add]; congr 1; omega
    have hshift : (0x8000 + b) / 2 ^ i = 2 ^ (15 - i) + b / 2 ^ i := by
      have h1 : 0x8000 = 2 ^ i * 2 ^ (15 - i) := by
        have : 0x8000 = 2 ^ 15 := by decide
        rw [this, ← Nat.pow_add]; congr 1; omega
      rw [h1, Nat.mul_add_div (Nat.pow_pos (by decide : 0 < 2))]
    rw [hshift]
    have heven : 2 ^ (15 - i) % 2 = 0 := by
      have : 15 - i = (14 - i) + 1 := by omega
      rw [this, Nat.pow_succ]; omega
    have hmod : (2 ^ (15 - i) + b / 2 ^ i) % 2 = (b / 2 ^ i) % 2 := by omega
    rw [hmod]
  · by_cases hi15 : i = 15
    · subst i
      have hbit : Nat.testBit 0x8000 15 = true := by decide
      rw [hbit, Bool.or_true]
      simp only [Nat.testBit_eq_decide_div_mod_eq]
      have hq : (0x8000 + b) / 2 ^ 15 = 1 := by omega
      rw [hq]
      decide
    · have hgt : 16 ≤ i := by omega
      have hpow : 2 ^ 16 ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) hgt
      have h1 : Nat.testBit b i = false := Nat.testBit_lt_two_pow (by omega)
      have h2 : Nat.testBit 0x8000 i = false := Nat.testBit_lt_two_pow (by omega)
      have h3 : Nat.testBit (0x8000 + b) i = false := Nat.testBit_lt_two_pow (by omega)
      rw [h1, h2, h3, Bool.or_false]

/-- Exact bit-pattern characterization of BF16 NaNs (`0x7F81..0x7FFF` and `0xFF81..0xFFFF`). -/
theorem bf16_is_nan_iff (b : Nat) (hb : b < 65536) :
    isBf16NaN b = true ↔ (0x7F81 ≤ b ∧ b ≤ 0x7FFF) ∨ (0xFF81 ≤ b ∧ b ≤ 0xFFFF) := by
  unfold isBf16NaN
  rw [and_0x7F80_eq_div_mod, and_0x007F_eq_mod]
  simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq]
  omega

/-- Pure kernel proof that `bf16AscKey` matches the exact `BitVec 16` MSL implementation
`nemo_bf16_asc_key` for every 16-bit pattern. -/
theorem bf16_asc_key_matches_metal (b : BitVec 16) :
    bf16AscKeyMetal b = bf16AscKey b.toNat := by
  have hb : b.toNat < 65536 := b.isLt
  have hnan_eq :
      ((b &&& 0x7F80#16) == 0x7F80#16 && (b &&& 0x007F#16) != 0x0000#16) =
      isBf16NaN b.toNat := by
    unfold isBf16NaN
    have h1 : ((b &&& 0x7F80#16) == 0x7F80#16) = (b.toNat &&& 0x7F80 == 0x7F80) := by
      cases h : ((b &&& 0x7F80#16) == 0x7F80#16)
      · symm
        simp only [beq_eq_false_iff_ne, ne_eq] at h ⊢
        intro he
        apply h
        apply BitVec.eq_of_toNat_eq
        simpa [BitVec.toNat_and] using he
      · symm
        simp only [beq_iff_eq] at h ⊢
        have := congrArg BitVec.toNat h
        simpa [BitVec.toNat_and] using this
    have h2 : ((b &&& 0x007F#16) != 0x0000#16) = (b.toNat &&& 0x007F != 0) := by
      cases h : ((b &&& 0x007F#16) != 0x0000#16)
      · symm
        simp only [bne_eq_false_iff_eq] at h ⊢
        have := congrArg BitVec.toNat h
        simpa [BitVec.toNat_and] using this
      · symm
        simp only [bne_iff_ne, ne_eq] at h ⊢
        intro he
        apply h
        apply BitVec.eq_of_toNat_eq
        simpa [BitVec.toNat_and] using he
    rw [h1, h2]
  unfold bf16AscKeyMetal bf16AscKey
  rw [hnan_eq]
  split
  · rfl
  · next hnn =>
    have hc_eq :
        (if b == 0x8000#16 then 0x0000#16 else b).toNat =
        (if b.toNat == 0x8000 then 0x0000 else b.toNat) := by
      by_cases hz : b.toNat = 0x8000
      · have hbz : b = 0x8000#16 := BitVec.eq_of_toNat_eq hz
        simp [hbz]
      · have hbz : b ≠ 0x8000#16 := fun h => hz (congrArg BitVec.toNat h)
        simp [hbz, hz]
    let c : BitVec 16 := if b == 0x8000#16 then 0x0000#16 else b
    let cn : Nat := if b.toNat == 0x8000 then 0x0000 else b.toNat
    have hcc : c.toNat = cn := hc_eq
    have hclt : cn < 65536 := by rw [← hcc]; exact c.isLt
    have hsign : ((c &&& 0x8000#16) != 0x0000#16) = (cn &&& 0x8000 != 0) := by
      cases h : ((c &&& 0x8000#16) != 0x0000#16)
      · symm
        simp only [bne_eq_false_iff_eq] at h ⊢
        have := congrArg BitVec.toNat h
        simpa [BitVec.toNat_and, hcc] using this
      · symm
        simp only [bne_iff_ne, ne_eq] at h ⊢
        intro he
        apply h
        apply BitVec.eq_of_toNat_eq
        simpa [BitVec.toNat_and, hcc] using he
    change (if (c &&& 0x8000#16) != 0x0000#16 then (~~~c).toNat else (c ||| 0x8000#16).toNat) =
           (if cn &&& 0x8000 != 0 then 65535 - cn else cn + 0x8000)
    rw [hsign]
    split
    · next hneg =>
      have hnot : (~~~c).toNat = 65535 - c.toNat := by
        rw [BitVec.toNat_not]
      rw [hnot, hcc]
    · next hpos =>
      have hcn_and : cn &&& 0x8000 = 0 := by
        simpa [bne_eq_false_iff_eq] using hpos
      have hcn_lt : cn < 0x8000 := by
        rw [and_0x8000_eq_bit15 cn hclt] at hcn_and
        split at hcn_and
        · assumption
        · omega
      rw [BitVec.toNat_or, hcc]
      exact or_0x8000_eq_add cn hcn_lt

/-- Every BF16 NaN (both quiet and signaling, either sign) maps to key `0`. -/
theorem bf16_asc_key_nan_zero (b : Nat) (hnan : isBf16NaN b = true) :
    bf16AscKey b = 0 := by
  simp [bf16AscKey, hnan]

/-- Negative infinity (`0xFF80`) maps to key `127`. -/
theorem bf16_asc_key_neg_inf : bf16AscKey 0xFF80 = 127 := by decide

/-- Minimum finite BF16 sentinel (`0xFF7F`, `-3.3895314e38`) maps to key `128`. -/
theorem bf16_asc_key_finfo_min : bf16AscKey 0xFF7F = 128 := by decide

/-- `+0.0` (`0x0000`) maps to key `0x8000` (`32768`). -/
theorem bf16_asc_key_pos_zero : bf16AscKey 0x0000 = 0x8000 := by decide

/-- `-0.0` (`0x8000`) canonicalizes to `+0.0` and shares key `0x8000`. -/
theorem bf16_asc_key_neg_zero_eq_pos_zero : bf16AscKey 0x8000 = bf16AscKey 0x0000 := by decide

/-- Positive infinity (`0x7F80`) maps to key `0xFF80` (`65408`). -/
theorem bf16_asc_key_pos_inf : bf16AscKey 0x7F80 = 0xFF80 := by decide

/-- Closed form of `bf16AscKey` on non-NaN non-negative patterns (`b ≤ 0x7F80`). -/
theorem bf16_asc_key_nonneg_eq (b : Nat) (hb : b ≤ 0x7F80) :
    bf16AscKey b = b + 0x8000 := by
  have hnn : isBf16NaN b = false := by
    cases h : isBf16NaN b
    · rfl
    · have := (bf16_is_nan_iff b (by omega)).mp h; omega
  have hne : (b == 0x8000) = false := beq_eq_false_iff_ne.mpr (by omega)
  have hand : b &&& 0x8000 = 0 := by
    rw [and_0x8000_eq_bit15 b (by omega)]; split <;> omega
  simp [bf16AscKey, hnn, hne, hand]

/-- Closed form of `bf16AscKey` on negative non-zero non-NaN patterns (`0x8001..0xFF80`). -/
theorem bf16_asc_key_neg_eq (b : Nat) (hlo : 0x8001 ≤ b) (hhi : b ≤ 0xFF80) :
    bf16AscKey b = 65535 - b := by
  have hnn : isBf16NaN b = false := by
    cases h : isBf16NaN b
    · rfl
    · have := (bf16_is_nan_iff b (by omega)).mp h; omega
  have hne : (b == 0x8000) = false := beq_eq_false_iff_ne.mpr (by omega)
  have hand : b &&& 0x8000 = 0x8000 := by
    rw [and_0x8000_eq_bit15 b (by omega)]; split <;> omega
  simp [bf16AscKey, hnn, hne, hand]

/-- Every NaN sorts strictly below `-∞` (`0 < 127`). -/
theorem bf16_asc_key_nan_lt_neg_inf (nan : Nat) (hnan : isBf16NaN nan = true) :
    bf16AscKey nan < bf16AscKey 0xFF80 := by
  rw [bf16_asc_key_nan_zero nan hnan, bf16_asc_key_neg_inf]
  omega

private theorem bf16_non_nan_cases (b : Nat) (hb : b < 65536) (hnn : isBf16NaN b = false) :
    b ≤ 0x7F80 ∨ b = 0x8000 ∨ (0x8001 ≤ b ∧ b ≤ 0xFF80) := by
  by_cases h : b ≤ 0x7F80 ∨ b = 0x8000 ∨ (0x8001 ≤ b ∧ b ≤ 0xFF80)
  · exact h
  · exfalso
    have hnan_b : isBf16NaN b = true := (bf16_is_nan_iff b hb).mpr (by omega)
    rw [hnn] at hnan_b
    contradiction

/-- Every NaN sorts strictly below every non-NaN BF16 value (including `-∞` and `-0.0`). -/
theorem bf16_asc_key_nan_lt_all_non_nan (nan x : Nat) (hx : x < 65536)
    (hnan : isBf16NaN nan = true) (hxn : isBf16NaN x = false) :
    bf16AscKey nan < bf16AscKey x := by
  rw [bf16_asc_key_nan_zero nan hnan]
  rcases bf16_non_nan_cases x hx hxn with hpos | hz | hneg
  · rw [bf16_asc_key_nonneg_eq x hpos]; omega
  · subst x; rw [bf16_asc_key_neg_zero_eq_pos_zero, bf16_asc_key_pos_zero]; omega
  · rw [bf16_asc_key_neg_eq x hneg.1 hneg.2]; omega

/-- Strictly order-preserving on non-negative non-NaN BF16 values (`0..0x7F80`). -/
theorem bf16_asc_key_pos_strict_mono (a b : Nat) (hab : a < b) (hb : b ≤ 0x7F80) :
    bf16AscKey a < bf16AscKey b := by
  rw [bf16_asc_key_nonneg_eq a (by omega), bf16_asc_key_nonneg_eq b hb]
  omega

/-- Strictly decreasing in bit pattern (hence increasing in signed real value)
on negative non-zero non-NaN BF16 values (`0x8001..0xFF80`). -/
theorem bf16_asc_key_neg_strict_anti (a b : Nat)
    (ha : 0x8001 ≤ a) (hab : a < b) (hb : b ≤ 0xFF80) :
    bf16AscKey b < bf16AscKey a := by
  rw [bf16_asc_key_neg_eq a ha (by omega), bf16_asc_key_neg_eq b (by omega) hb]
  omega

/-- Every negative non-zero non-NaN sorts strictly below every non-negative non-NaN. -/
theorem bf16_asc_key_neg_lt_nonneg (a b : Nat)
    (ha_lo : 0x8001 ≤ a) (ha_hi : a ≤ 0xFF80) (hb : b ≤ 0x7F80) :
    bf16AscKey a < bf16AscKey b := by
  rw [bf16_asc_key_neg_eq a ha_lo ha_hi, bf16_asc_key_nonneg_eq b hb]
  omega

/-- Every negative non-zero non-NaN also sorts strictly below `-0.0` (`0x8000`). -/
theorem bf16_asc_key_neg_lt_neg_zero (a : Nat)
    (ha_lo : 0x8001 ≤ a) (ha_hi : a ≤ 0xFF80) :
    bf16AscKey a < bf16AscKey 0x8000 := by
  rw [bf16_asc_key_neg_zero_eq_pos_zero]
  exact bf16_asc_key_neg_lt_nonneg a 0x0000 ha_lo ha_hi (by omega)

/-- Output range bound: `bf16AscKey b < 65536` for every 16-bit BF16 pattern `b < 65536`. -/
theorem bf16_asc_key_lt_65536 (b : Nat) (hb : b < 65536) :
    bf16AscKey b < 65536 := by
  cases h : isBf16NaN b
  · rcases bf16_non_nan_cases b hb h with hpos | hz | hneg
    · rw [bf16_asc_key_nonneg_eq b hpos]; omega
    · subst b; rw [bf16_asc_key_neg_zero_eq_pos_zero, bf16_asc_key_pos_zero]; omega
    · rw [bf16_asc_key_neg_eq b hneg.1 hneg.2]; omega
  · rw [bf16_asc_key_nan_zero b h]; omega

/-- Among non-NaN BF16 values, keys collide if and only if patterns are equal
or are the canonicalized signed-zero pair (`-0.0`, `+0.0`). -/
theorem bf16_asc_key_non_nan_eq_iff (a b : Nat) (ha : a < 65536) (hb : b < 65536)
    (han : isBf16NaN a = false) (hbn : isBf16NaN b = false) :
    bf16AscKey a = bf16AscKey b ↔
      a = b ∨ (a = 0x8000 ∧ b = 0x0000) ∨ (a = 0x0000 ∧ b = 0x8000) := by
  constructor
  · intro heq
    rcases bf16_non_nan_cases a ha han with hap | haz | haneg <;>
      rcases bf16_non_nan_cases b hb hbn with hbp | hbz | hbneg
    · rw [bf16_asc_key_nonneg_eq a hap, bf16_asc_key_nonneg_eq b hbp] at heq; omega
    · subst b; rw [bf16_asc_key_nonneg_eq a hap, bf16_asc_key_neg_zero_eq_pos_zero, bf16_asc_key_pos_zero] at heq; omega
    · rw [bf16_asc_key_nonneg_eq a hap, bf16_asc_key_neg_eq b hbneg.1 hbneg.2] at heq; omega
    · subst a; rw [bf16_asc_key_neg_zero_eq_pos_zero, bf16_asc_key_pos_zero, bf16_asc_key_nonneg_eq b hbp] at heq; omega
    · subst a; subst b; left; rfl
    · subst a; rw [bf16_asc_key_neg_zero_eq_pos_zero, bf16_asc_key_pos_zero, bf16_asc_key_neg_eq b hbneg.1 hbneg.2] at heq; omega
    · rw [bf16_asc_key_neg_eq a haneg.1 haneg.2, bf16_asc_key_nonneg_eq b hbp] at heq; omega
    · subst b; rw [bf16_asc_key_neg_eq a haneg.1 haneg.2, bf16_asc_key_neg_zero_eq_pos_zero, bf16_asc_key_pos_zero] at heq; omega
    · rw [bf16_asc_key_neg_eq a haneg.1 haneg.2, bf16_asc_key_neg_eq b hbneg.1 hbneg.2] at heq; omega
  · intro h
    rcases h with rfl | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rfl
    · exact bf16_asc_key_neg_zero_eq_pos_zero
    · exact bf16_asc_key_neg_zero_eq_pos_zero.symm


/-! ## 3. MXFP4 E8M0 Fast LUT Exponent Shift & Grouped MoE Tile Upper Bound -/

/-- Fast IEEE-754 FP32 bit construction for `4 * 2^(e - 127) = 2^((e + 2) - 127)`
used by `nemo_mpp_moe_unpack8_fast` / `nemo_mpp_moe_unpack8_guarded`. -/
def e8m0FastBits (e : Nat) : Nat := (e + 2) <<< 23

/-- For `e ≤ 252`, `e + 2` lies strictly inside the normal IEEE-754 FP32 biased
exponent range `[2, 254]` (never subnormal `0`, never Inf/NaN `255`), the packed
word fits in `u32` with sign `0` and mantissa `0`, and represents `2^((e-127)+2)`. -/
theorem e8m0_fast_shift_normal (e : Nat) (he : e ≤ 252) :
    2 ≤ e + 2 ∧
    e + 2 ≤ 254 ∧
    e8m0FastBits e < 2 ^ 32 ∧
    e8m0FastBits e >>> 31 = 0 ∧
    (e8m0FastBits e >>> 23) &&& 0xFF = e + 2 ∧
    e8m0FastBits e &&& 0x7FFFFF = 0 ∧
    ((e + 2 : Nat) : Int) - 127 = ((e : Int) - 127) + 2 := by
  have hsh : e8m0FastBits e = (e + 2) * 2 ^ 23 := by
    unfold e8m0FastBits
    rw [Nat.shiftLeft_eq]
  have hdiv23 : e8m0FastBits e >>> 23 = e + 2 := by
    rw [Nat.shiftRight_eq_div_pow, hsh]
    exact Nat.mul_div_cancel (e + 2) (by decide)
  have hmod256 : (e + 2) &&& 0xFF = e + 2 := by
    have : (e + 2) &&& 0xFF = (e + 2) % 256 := by
      simpa using Nat.and_two_pow_sub_one_eq_mod (e + 2) 8
    rw [this, Nat.mod_eq_of_lt (by omega)]
  have hmant : e8m0FastBits e &&& 0x7FFFFF = 0 := by
    have : e8m0FastBits e &&& 0x7FFFFF = e8m0FastBits e % 2 ^ 23 := by
      simpa using Nat.and_two_pow_sub_one_eq_mod (e8m0FastBits e) 23
    rw [this, hsh, Nat.mul_mod_left]
  have hsign : e8m0FastBits e >>> 31 = 0 := by
    rw [Nat.shiftRight_eq_div_pow, hsh]
    exact Nat.div_eq_of_lt (by omega)
  refine ⟨by omega, by omega, by rw [hsh]; omega, hsign, ?_, hmant, by omega⟩
  rw [hdiv23, hmod256]

/-- Exact guard threshold proof: for `e ∈ {253, 254, 255}`, `e + 2 ≥ 255`,
so `e < 253` is the exact condition keeping `e + 2` in the normal FP32 range `[1, 254]`. -/
theorem e8m0_guard_threshold_exact (e : Nat) (he : e < 256) :
    (e ∈ ([253, 254, 255] : List Nat) → 255 ≤ e + 2) ∧
    (1 ≤ e + 2 ∧ e + 2 ≤ 254 ↔ e < 253) := by
  constructor
  · intro hmem
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
    omega
  · omega

/-- Integer ceiling division `(a + b - 1) / b` (used for MoE tile counts). -/
def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b

/-- Closed-form tile capacity upper bound matching `mk_nemo_moe_sort_setup`. -/
def maxTiles (m_r bm E : Nat) : Nat := min m_r ((m_r + bm - 1) / bm + E)

/-- Exact total number of expert tiles across a histogram `hist`. -/
def totalTiles (hist : List Nat) (bm : Nat) : Nat :=
  (hist.map (fun h => ceilDiv h bm)).sum

private theorem ceilDiv_le_self (h bm : Nat) (hbm : 0 < bm) :
    ceilDiv h bm ≤ h := by
  unfold ceilDiv
  by_cases hh : h = 0
  · subst h
    have : (bm - 1) / bm = 0 := Nat.div_eq_of_lt (by omega)
    simpa using this
  · have hpos : 1 ≤ h := by omega
    have hmul : h ≤ h * bm := by
      calc h = h * 1 := (Nat.mul_one h).symm
        _ ≤ h * bm := Nat.mul_le_mul_left h hbm
    have hnum : h + bm - 1 < (h + 1) * bm := by
      rw [Nat.add_mul, Nat.one_mul]
      omega
    have := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at hnum)
    omega

private theorem ceilDiv_le_div_succ (h bm : Nat) (hbm : 0 < bm) :
    ceilDiv h bm ≤ h / bm + 1 := by
  unfold ceilDiv
  have hmod : h % bm < bm := Nat.mod_lt h hbm
  have hdiv : bm * (h / bm) + h % bm = h := Nat.div_add_mod h bm
  have hnum : h + bm - 1 < (h / bm + 2) * bm := by
    rw [Nat.add_mul]
    have : 2 * bm = bm + bm := by omega
    rw [this, Nat.mul_comm (h / bm) bm]
    omega
  have := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at hnum)
  omega

private theorem sum_div_le_div_sum (hist : List Nat) (bm : Nat) (hbm : 0 < bm) :
    (hist.map (fun h => h / bm)).sum ≤ hist.sum / bm := by
  induction hist with
  | nil => simp
  | cons h hs ih =>
      simp only [List.map_cons, List.sum_cons]
      have h1 : bm * (h / bm) ≤ h := by
        have := Nat.div_add_mod h bm; omega
      have h2 : bm * (hs.sum / bm) ≤ hs.sum := by
        have := Nat.div_add_mod hs.sum bm; omega
      have hmul : bm * (h / bm + hs.sum / bm) ≤ h + hs.sum := by
        rw [Nat.mul_add]; omega
      have hstep : h / bm + hs.sum / bm ≤ (h + hs.sum) / bm :=
        (Nat.le_div_iff_mul_le hbm).mpr (by rwa [Nat.mul_comm])
      exact Nat.le_trans (Nat.add_le_add_left ih (h / bm)) hstep

/-- Every route histogram with `∑ h_e ≤ m_r` generates at most `m_r` tiles. -/
theorem totalTiles_le_routes (hist : List Nat) (m_r bm : Nat)
    (hbm : 0 < bm) (hsum : hist.sum ≤ m_r) :
    totalTiles hist bm ≤ m_r := by
  have hle : ∀ hs : List Nat, totalTiles hs bm ≤ hs.sum := by
    intro hs
    induction hs with
    | nil => simp [totalTiles]
    | cons h t ih =>
        simp only [totalTiles, List.map_cons, List.sum_cons] at ih ⊢
        exact Nat.add_le_add (ceilDiv_le_self h bm hbm) ih
  exact Nat.le_trans (hle hist) hsum

/-- Every route histogram of length `E` with `∑ h_e ≤ m_r` generates at most
`ceilDiv m_r bm + E` tiles (in fact at most `m_r / bm + E`). -/
theorem totalTiles_le_div_plus_experts (hist : List Nat) (m_r bm E : Nat)
    (hbm : 0 < bm) (hlen : hist.length = E) (hsum : hist.sum ≤ m_r) :
    totalTiles hist bm ≤ ceilDiv m_r bm + E := by
  have hsplit : ∀ hs : List Nat,
      totalTiles hs bm ≤ (hs.map (fun h => h / bm)).sum + hs.length := by
    intro hs
    induction hs with
    | nil => simp [totalTiles]
    | cons h t ih =>
        simp only [totalTiles, List.map_cons, List.sum_cons, List.length_cons] at ih ⊢
        have hc := ceilDiv_le_div_succ h bm hbm
        omega
  have h1 := hsplit hist
  have h2 := sum_div_le_div_sum hist bm hbm
  have h3 : hist.sum / bm ≤ m_r / bm := Nat.div_le_div_right hsum
  have h4 : m_r / bm ≤ ceilDiv m_r bm := by
    unfold ceilDiv
    exact Nat.div_le_div_right (by omega)
  omega

/-- Grouped MoE tile upper bound: `maxTiles m_r bm E = min m_r ((m_r + bm - 1) / bm + E)`
never drops a valid tile whenever `∑_{e < E} h_e ≤ m_r` and `bm > 0`. -/
theorem maxTiles_upper_bound (hist : List Nat) (m_r bm E : Nat)
    (hbm : 0 < bm) (hlen : hist.length = E) (hsum : hist.sum ≤ m_r) :
    totalTiles hist bm ≤ maxTiles m_r bm E ∧
    min (totalTiles hist bm) (maxTiles m_r bm E) = totalTiles hist bm := by
  have hle : totalTiles hist bm ≤ maxTiles m_r bm E :=
    Nat.le_min.mpr ⟨totalTiles_le_routes hist m_r bm hbm hsum,
                    totalTiles_le_div_plus_experts hist m_r bm E hbm hlen hsum⟩
  exact ⟨hle, Nat.min_eq_left hle⟩


/-! ## 4. Adaptive MTP Depth, NAX `fcol = 2 * fn` K-Bijection & `q8_a8` Centering -/

/-- Effective MTP depth cap `min reqDepth cfgDepth`. -/
def mtpDepthCap (reqDepth cfgDepth : Nat) : Nat := min reqDepth cfgDepth

/-- Mistral 5 configures `mtp_config.depth = 3`, keeping verify blocks within
`T = d + 1 ≤ 4` (matching `_verify_gdp` and well inside GDP's `T ≤ 8` snapshot cap). -/
theorem nemo_mtp_verify_block_bound (reqDepth : Nat) :
    mtpDepthCap reqDepth 3 ≤ 3 ∧
    1 ≤ mtpDepthCap reqDepth 3 + 1 ∧
    mtpDepthCap reqDepth 3 + 1 ≤ 4 := by
  unfold mtpDepthCap
  omega

/-- Integer-scaled prefix survival factor `S * ∏_{j < k} (p j / S)`. -/
def mtpSurv (S : Nat) (p : Nat → Nat) : Nat → Nat
  | 0 => S
  | k + 1 => (mtpSurv S p k * p k) / S

/-- Integer-scaled expected emitted tokens `S * (1 + p_0 + p_0*p_1 + ... + ∏_{j < d} p_j)`
used by `_DepthController`'s objective `score(d) = expTok(d) / t_est(d)`. -/
def mtpExpTok (S : Nat) (p : Nat → Nat) : Nat → Nat
  | 0 => S
  | d + 1 => mtpExpTok S p d + mtpSurv S p (d + 1)

/-- Adaptive MTP expected token utility is bounded in `[S, (d + 1) * S]`,
non-decreasing in `d`, has diminishing marginal gains, and at `d = 1` equals
`S + p 0` (matching `DepthController.expectedTokens` verbatim). -/
theorem mtp_exp_tok_properties (S : Nat) (hS : 0 < S) (p : Nat → Nat)
    (hp : ∀ j, p j ≤ S) (d : Nat) :
    mtpSurv S p (d + 1) ≤ mtpSurv S p d ∧
    mtpSurv S p d ≤ S ∧
    S ≤ mtpExpTok S p d ∧
    mtpExpTok S p d ≤ (d + 1) * S ∧
    mtpExpTok S p d ≤ mtpExpTok S p (d + 1) ∧
    mtpExpTok S p (d + 2) - mtpExpTok S p (d + 1) ≤
      mtpExpTok S p (d + 1) - mtpExpTok S p d ∧
    mtpExpTok S p 1 = S + p 0 := by
  have hsurv : ∀ k, mtpSurv S p (k + 1) ≤ mtpSurv S p k ∧ mtpSurv S p k ≤ S := by
    intro k
    induction k with
    | zero =>
        refine ⟨?_, Nat.le_refl S⟩
        calc mtpSurv S p 1
            = (S * p 0) / S := rfl
          _ ≤ (S * S) / S := Nat.div_le_div_right (Nat.mul_le_mul_left S (hp 0))
          _ = S := Nat.mul_div_cancel S hS
    | succ k ih =>
        have hstep : mtpSurv S p (k + 2) ≤ mtpSurv S p (k + 1) := by
          calc mtpSurv S p (k + 2)
              = (mtpSurv S p (k + 1) * p (k + 1)) / S := rfl
            _ ≤ (mtpSurv S p (k + 1) * S) / S :=
                Nat.div_le_div_right (Nat.mul_le_mul_left _ (hp (k + 1)))
            _ = mtpSurv S p (k + 1) := Nat.mul_div_cancel _ hS
        exact ⟨hstep, Nat.le_trans ih.1 ih.2⟩
  have hbounds : ∀ k, S ≤ mtpExpTok S p k ∧ mtpExpTok S p k ≤ (k + 1) * S := by
    intro k
    induction k with
    | zero => simp [mtpExpTok]
    | succ k ih =>
        have hk := (hsurv (k + 1)).2
        simp only [mtpExpTok]
        rw [Nat.add_mul, Nat.one_mul]
        omega
  have hs := hsurv d
  have hs1 := hsurv (d + 1)
  have hb := hbounds d
  refine ⟨hs.1, hs.2, hb.1, hb.2, ?_, ?_, ?_⟩
  · simp only [mtpExpTok]; omega
  · simp only [mtpExpTok]
    have h1 : mtpExpTok S p d + mtpSurv S p (d + 1) + mtpSurv S p (d + 2) -
        (mtpExpTok S p d + mtpSurv S p (d + 1)) = mtpSurv S p (d + 2) := by omega
    have h2 : mtpExpTok S p d + mtpSurv S p (d + 1) - mtpExpTok S p d = mtpSurv S p (d + 1) := by omega
    rw [h1, h2]
    exact hs1.1
  · simp only [mtpExpTok, mtpSurv]
    rw [Nat.mul_comm S (p 0), Nat.mul_div_cancel (p 0) hS]

/-- Hysteresis switching rule (`HYSTERESIS = 1.03 = 103 / 100`): exact ties never
switch, and any accepted switch yields a strictly greater score. -/
theorem mtp_hysteresis_strict (sNew sCur : Nat) (hcur : 0 < sCur) :
    ¬ (sCur * 100 > sCur * 103) ∧
    (sNew * 100 > sCur * 103 → sCur < sNew) := by
  omega

/-- NAX `(16, 32, 32)` NT K-coordinate mapping `fcol = 2 * fn + j = 2 * (4 * laneGroup) + j`
used in `mk_nemo_dsa_score_nax`, `mk_nemo_bf16_nax_*`, and `mk_nemo_mxfp4_*_grouped_nax`. -/
def fcol (laneGroup j : Nat) : Nat := 2 * (4 * laneGroup) + j

/-- Inverse K-coordinate decoding: `laneGroup` and intra-vector lane offset `j`. -/
def fcolGroup (k : Nat) : Nat := k / 8
def fcolOffset (k : Nat) : Nat := k % 8

/-- `fcol` maps `{0..3} × {0..7}` into `{0..31}`. -/
theorem fcol_bounds (laneGroup j : Nat) (hlg : laneGroup < 4) (hj : j < 8) :
    fcol laneGroup j < 32 := by
  unfold fcol; omega

/-- `fcol` is injective on `{0..3} × {0..7}` (zero duplicate K elements). -/
theorem fcol_injective (lg1 j1 lg2 j2 : Nat)
    (_hlg1 : lg1 < 4) (hj1 : j1 < 8) (_hlg2 : lg2 < 4) (hj2 : j2 < 8)
    (heq : fcol lg1 j1 = fcol lg2 j2) :
    lg1 = lg2 ∧ j1 = j2 := by
  unfold fcol at heq; omega

/-- Left inverse of `fcol`: decoding recovers `(laneGroup, j)`. -/
theorem fcol_left_inv (laneGroup j : Nat) (hj : j < 8) :
    fcolGroup (fcol laneGroup j) = laneGroup ∧
    fcolOffset (fcol laneGroup j) = j := by
  unfold fcolGroup fcolOffset fcol; omega

/-- Right inverse / surjectivity of `fcol`: every `k ∈ {0..31}` is hit exactly once
(zero dropped K elements). -/
theorem fcol_right_inv (k : Nat) (hk : k < 32) :
    fcolGroup k < 4 ∧
    fcolOffset k < 8 ∧
    fcol (fcolGroup k) (fcolOffset k) = k := by
  unfold fcolGroup fcolOffset fcol; omega

/-- Apple G17D SIMD lane coordinates `(fm, laneGroup)` from `lane < 32` match
`qid = lane >> 2; fm = (qid & 4) | ((lane >> 1) & 3); lg = (qid & 2) | (lane & 1)`. -/
def naxFm (lane : Nat) : Nat :=
  let qid := lane >>> 2
  (qid &&& 4) ||| ((lane >>> 1) &&& 3)

def naxLaneGroup (lane : Nat) : Nat :=
  let qid := lane >>> 2
  (qid &&& 2) ||| (lane &&& 1)

/-- The 32 SIMD lanes bijectively cover all 8 row positions × 4 K-groups (`fcol`),
so every row group receives all 32 K indices via `fcol (naxLaneGroup lane) j`. -/
theorem nax_lane_coord_bijection (lane : Nat) (hl : lane < 32) :
    naxFm lane < 8 ∧
    naxLaneGroup lane < 4 ∧
    ∀ l2, l2 < 32 → naxFm l2 = naxFm lane → naxLaneGroup l2 = naxLaneGroup lane → l2 = lane := by
  have : lane = 0 ∨ lane = 1 ∨ lane = 2 ∨ lane = 3 ∨ lane = 4 ∨ lane = 5 ∨ lane = 6 ∨ lane = 7 ∨
         lane = 8 ∨ lane = 9 ∨ lane = 10 ∨ lane = 11 ∨ lane = 12 ∨ lane = 13 ∨ lane = 14 ∨ lane = 15 ∨
         lane = 16 ∨ lane = 17 ∨ lane = 18 ∨ lane = 19 ∨ lane = 20 ∨ lane = 21 ∨ lane = 22 ∨ lane = 23 ∨
         lane = 24 ∨ lane = 25 ∨ lane = 26 ∨ lane = 27 ∨ lane = 28 ∨ lane = 29 ∨ lane = 30 ∨ lane = 31 := by
    omega
  refine ⟨?_, ?_, ?_⟩
  · rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
  · rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
  · intro l2 hl2 hfm hlg
    have h2 : l2 = 0 ∨ l2 = 1 ∨ l2 = 2 ∨ l2 = 3 ∨ l2 = 4 ∨ l2 = 5 ∨ l2 = 6 ∨ l2 = 7 ∨
              l2 = 8 ∨ l2 = 9 ∨ l2 = 10 ∨ l2 = 11 ∨ l2 = 12 ∨ l2 = 13 ∨ l2 = 14 ∨ l2 = 15 ∨
              l2 = 16 ∨ l2 = 17 ∨ l2 = 18 ∨ l2 = 19 ∨ l2 = 20 ∨ l2 = 21 ∨ l2 = 22 ∨ l2 = 23 ∨
              l2 = 24 ∨ l2 = 25 ∨ l2 = 26 ∨ l2 = 27 ∨ l2 = 28 ∨ l2 = 29 ∨ l2 = 30 ∨ l2 = 31 := by
      omega
    have hdec : ∀ x : Fin 32, ∀ y : Fin 32,
        naxFm y.val = naxFm x.val → naxLaneGroup y.val = naxLaneGroup x.val → y.val = x.val := by
      decide
    exact hdec ⟨lane, hl⟩ ⟨l2, hl2⟩ hfm hlg

/-- Signed 8-bit two's-complement interpretation of an unsigned byte `x < 256`. -/
def toInt8 (x : Nat) : Int :=
  if x < 128 then (x : Int) else (x : Int) - 256

/-- Bytewise `w ^ 0x80` interpreted as `int8_t` equals exact `(w : Int) - 128`
for every unsigned Q8 weight byte `w < 256` (matching `wg ^ 0x80808080u`). -/
theorem xor_0x80_as_int8_eq_sub_128 (w : Nat) (hw : w < 256) :
    toInt8 (w ^^^ 0x80) = (w : Int) - 128 := by
  have hxor : w ^^^ 0x80 = if w < 128 then w + 128 else w - 128 := by
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_xor]
    by_cases hi : i < 7
    · have h80 : Nat.testBit 0x80 i = false := by
        have : (0x80 : Nat) = 2 ^ 7 := by decide
        rw [this, Nat.testBit_two_pow]
        exact decide_eq_false (by omega)
      rw [h80, Bool.xor_false]
      have hpow : 2 ^ i * 2 ^ (7 - i) = 128 := by
        have h1 : 2 ^ i * 2 ^ (7 - i) = 2 ^ 7 := by rw [← Nat.pow_add]; congr 1; omega
        simpa using h1
      have heven : 2 ^ (7 - i) % 2 = 0 := by
        have : 7 - i = (6 - i) + 1 := by omega
        rw [this, Nat.pow_succ]; omega
      split
      · simp only [Nat.testBit_eq_decide_div_mod_eq]
        have hdiv : (w + 128) / 2 ^ i = w / 2 ^ i + 2 ^ (7 - i) := by
          rw [← hpow, Nat.add_mul_div_left _ _ (Nat.pow_pos (by decide : 0 < 2))]
        rw [hdiv]
        have hmod : (w / 2 ^ i + 2 ^ (7 - i)) % 2 = (w / 2 ^ i) % 2 := by omega
        rw [hmod]
      · next hge =>
        simp only [Nat.testBit_eq_decide_div_mod_eq]
        have hsub : w = (w - 128) + 128 := by omega
        have hdiv : w / 2 ^ i = (w - 128) / 2 ^ i + 2 ^ (7 - i) := by
          conv => lhs; rw [hsub]
          rw [← hpow, Nat.add_mul_div_left _ _ (Nat.pow_pos (by decide : 0 < 2))]
        rw [hdiv]
        have hmod : ((w - 128) / 2 ^ i + 2 ^ (7 - i)) % 2 = ((w - 128) / 2 ^ i) % 2 := by omega
        rw [hmod]
    · by_cases hi7 : i = 7
      · subst i
        have h80 : Nat.testBit 0x80 7 = true := by decide
        rw [h80, Bool.xor_true]
        simp only [Nat.testBit_eq_decide_div_mod_eq]
        split
        · next hlt =>
          have q1 : w / 2 ^ 7 = 0 := by omega
          have q2 : (w + 128) / 2 ^ 7 = 1 := by omega
          rw [q1, q2]; decide
        · next hge =>
          have q1 : w / 2 ^ 7 = 1 := by omega
          have q2 : (w - 128) / 2 ^ 7 = 0 := by omega
          rw [q1, q2]; decide
      · have hge8 : 8 ≤ i := by omega
        have hpow : 2 ^ 8 ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) hge8
        have hw0 : Nat.testBit w i = false := Nat.testBit_lt_two_pow (by omega)
        have h80 : Nat.testBit 0x80 i = false := Nat.testBit_lt_two_pow (by omega)
        rw [hw0, h80, Bool.xor_false]
        split
        · exact (Nat.testBit_lt_two_pow (by omega)).symm
        · exact (Nat.testBit_lt_two_pow (by omega)).symm
  rw [hxor]
  unfold toInt8
  split <;> split <;> omega

/-- Pointwise `q8_a8` centering identity in `Int`. -/
theorem q8_a8_centering_pointwise (w a : Int) :
    w * a = (w - 128) * a + 128 * a := by
  rw [Int.sub_mul]
  omega

/-- Exact uncentered dot product `∑ w_i * a_i`. -/
def dotInt (ps : List (Int × Int)) : Int :=
  (ps.map (fun p => p.1 * p.2)).sum

/-- Centered `int8_t × int8_t → int32_t` dot product `∑ (w_i - 128) * a_i`. -/
def dotCentered (ps : List (Int × Int)) : Int :=
  (ps.map (fun p => (p.1 - 128) * p.2)).sum

/-- Group activation sum `ra = ∑ a_i`. -/
def sumAct (ps : List (Int × Int)) : Int :=
  (ps.map (fun p => p.2)).sum

/-- List-lifted `q8_a8` centering identity:
`∑ w_i * a_i = ∑ (w_i - 128) * a_i + 128 * ∑ a_i`, proving exactness of the
`wg ^ 0x80808080u` + `128 * ra` W8A8 NAX accumulation formula. -/
theorem q8_a8_centering_list (ps : List (Int × Int)) :
    dotInt ps = dotCentered ps + 128 * sumAct ps := by
  induction ps with
  | nil => simp [dotInt, dotCentered, sumAct]
  | cons p rest ih =>
      simp only [dotInt, dotCentered, sumAct, List.map_cons, List.sum_cons] at ih ⊢
      have hp := q8_a8_centering_pointwise p.1 p.2
      rw [Int.mul_add]
      omega

/-- Exact affine dequantization identity matching `nemo_mpp_linear.metal`:
`∑ (sw * w_i + bw) * a_i = sw * (∑ (w_i - 128) * a_i + 128 * ra) + bw * ra`. -/
theorem q8_a8_affine_group_exact (sw bw : Int) (ps : List (Int × Int)) :
    (ps.map (fun p => (sw * p.1 + bw) * p.2)).sum =
      sw * (dotCentered ps + 128 * sumAct ps) + bw * sumAct ps := by
  have h1 : (ps.map (fun p => (sw * p.1 + bw) * p.2)).sum =
      sw * dotInt ps + bw * sumAct ps := by
    induction ps with
    | nil => simp [dotInt, sumAct]
    | cons p rest ih =>
        simp only [dotInt, sumAct, List.map_cons, List.sum_cons] at ih ⊢
        rw [Int.add_mul, Int.mul_assoc, Int.mul_add, Int.mul_add]
        omega
  rw [h1, q8_a8_centering_list ps]

end Nemo

#print axioms Nemo.mod_ne_of_lt_diff_lt
#print axioms Nemo.verify_nkeep_bounds
#print axioms Nemo.zero_nkeep_wraps_negative
#print axioms Nemo.verify_pos_conservation
#print axioms Nemo.conv_snapshot_slice_bounds
#print axioms Nemo.ring_preblock_disjoint_from_block
#print axioms Nemo.ring_rollback_disjoint
#print axioms Nemo.ring_rollback_disjoint_interval
#print axioms Nemo.writeBlock_preserves_disjoint
#print axioms Nemo.writeBlock_reads_written
#print axioms Nemo.conv_ring_zero_copy_rollback_sound
#print axioms Nemo.nemo_gdp_cap_11_sound
#print axioms Nemo.bf16_is_nan_iff
#print axioms Nemo.bf16_asc_key_matches_metal
#print axioms Nemo.bf16_asc_key_nan_zero
#print axioms Nemo.bf16_asc_key_neg_inf
#print axioms Nemo.bf16_asc_key_finfo_min
#print axioms Nemo.bf16_asc_key_pos_zero
#print axioms Nemo.bf16_asc_key_neg_zero_eq_pos_zero
#print axioms Nemo.bf16_asc_key_pos_inf
#print axioms Nemo.bf16_asc_key_nonneg_eq
#print axioms Nemo.bf16_asc_key_neg_eq
#print axioms Nemo.bf16_asc_key_nan_lt_neg_inf
#print axioms Nemo.bf16_asc_key_nan_lt_all_non_nan
#print axioms Nemo.bf16_asc_key_pos_strict_mono
#print axioms Nemo.bf16_asc_key_neg_strict_anti
#print axioms Nemo.bf16_asc_key_neg_lt_nonneg
#print axioms Nemo.bf16_asc_key_neg_lt_neg_zero
#print axioms Nemo.bf16_asc_key_lt_65536
#print axioms Nemo.bf16_asc_key_non_nan_eq_iff
#print axioms Nemo.e8m0_fast_shift_normal
#print axioms Nemo.e8m0_guard_threshold_exact
#print axioms Nemo.totalTiles_le_routes
#print axioms Nemo.totalTiles_le_div_plus_experts
#print axioms Nemo.maxTiles_upper_bound
#print axioms Nemo.nemo_mtp_verify_block_bound
#print axioms Nemo.mtp_exp_tok_properties
#print axioms Nemo.mtp_hysteresis_strict
#print axioms Nemo.fcol_bounds
#print axioms Nemo.fcol_injective
#print axioms Nemo.fcol_left_inv
#print axioms Nemo.fcol_right_inv
#print axioms Nemo.nax_lane_coord_bijection
#print axioms Nemo.xor_0x80_as_int8_eq_sub_128
#print axioms Nemo.q8_a8_centering_pointwise
#print axioms Nemo.q8_a8_centering_list
#print axioms Nemo.q8_a8_affine_group_exact
