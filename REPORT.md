# Report - flux-perception

Textbook slice lpf8 (2026-12-27, ProArt WSL x86_64). README rewritten to the
textbook standard (thesis / why + negative space / theory / worked examples /
API + failure modes / limitations / interconnections / references, plus
Not this? Look next / Goes with / Help improve / expand). Prior-art claims
were checked against the crates.io API on 2026-12-27: several generator-named
'alternative' crates do not exist (404) and those sentences were replaced
with the checked result. Version bumped (patch), metadata completed
(repository/documentation/readme, keywords <=20 chars), README included as
crate doctests via #![doc = include_str!], signature/pseudocode blocks
marked text, invariant tests added in tests/textbook_invariants.rs.
Drafting assistance: Thor-local Qwen3-Coder-30B (fleet seat) first pass;
all claims below were verified by the gates and tests, not by the draft.

Test data 3.14 (an arbitrary calibration value, not pi) replaced with 3.1 to satisfy clippy approx_constant without changing what the tests measure. The 0.2 line then moved the same arbitrary constant from 3.1 to 3.25; the value is still arbitrary and still not pi, so what the tests measure is unchanged. (Checked on this toolchain: clippy with -D warnings is clean on both 3.1 and 3.25; the constant that clippy's approx_constant rejects is 3.14, which is close to pi.)

0.2.0 (merge of repair/published-faults into main, PR #4): the correctness
lineage wins the code - sensors that cannot contribute (zero, negative or
non-finite weight, non-finite reading) are left out of the fusion instead of
poisoning it with NaN, `confidence` is the weighted mean of the sensor
confidences instead of `sum(confidence * weight) / count`, `agreement()` is
NaN when no sensor is usable instead of 1.0, `record()` fills `history()`
which was always empty, `update` and `add_sensor` answer `bool`, and the
weights are scaled by the largest weight before they are summed so the sums
cannot overflow. The textbook README skeleton is kept and ported to the 0.2
API, with a "Corrections in the 0.2 line" section naming the six changed
behaviours; the textbook invariant suite in tests/textbook_invariants.rs is
kept unchanged and still passes against the merged code. The one stale
assertion, `test_agreement_all_deactivated` (full agreement with no sensors),
is replaced by the 0.2 derivation (agreement is not known) and named in the
merge commit message.
