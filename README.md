# flux-perception

> Confidence-weighted sensor fusion engine for multi-source signal aggregation.

Several sensors measure the same thing and disagree a little. This crate combines them
into one value, trusting the better ones more, and tells you how well they agree.

## Quick start

```toml
[dependencies]
flux-perception = "0.2"
```

```rust
use flux_perception::Engine;

// Ignore any reading with a confidence of 0.2 or less.
let mut engine = Engine::new(0.2);
// id, weight, correction added to every reading
engine.add_sensor(1, 2.0, 0.0); // the good depth sounder counts double
engine.add_sensor(2, 1.0, -0.5); // this one reads half a metre too deep

// id, value, confidence from 0 to 1, time
assert!(engine.update(1, 4.0, 1.0, 100));
assert!(engine.update(2, 5.1, 1.0, 100)); // counts as 4.6

let depth = engine.read();
assert!((depth.value - 4.2).abs() < 1e-9); // (4.0 * 2 + 4.6 * 1) / 3
assert_eq!(depth.source_count, 2);

// A bad reading is refused, and that sensor sits out until its next good one.
assert!(!engine.update(2, f64::NAN, 1.0, 101));
assert_eq!(engine.read().source_count, 1);
```

Check `source_count` before you use `value`: with no usable sensor it is 0, and `value` is
only a placeholder. Times are kept but never checked, so an old reading keeps counting.
[newest-only](https://github.com/SuperInstance/newest-only) can drop old ones first.

`cargo run --example three_sounders` shows a sensor drifting away from two others.

## Why it exists

`flux-perception` is a Rust crate implementing a **sensor fusion engine** — it takes readings from multiple sensors, each with their own weight, bias, and confidence, and produces a single `FusedSignal` representing the best estimate of reality.

It is **not** a general-purpose statistics or machine learning library. It is **not** a Bayesian inference engine or a Kalman filter. It is **not** a sensor driver or hardware abstraction layer. When you need probabilistic reasoning, adaptive filtering, or real-time control, consider `rusty-machine`, `statrs`, or `filter-rs`.

Prior-art check (2026-12-27, crates.io API): a `sensor-fusion` crate exists on crates.io; its feature set was not audited for this note, so no feature comparison is claimed.

## Corrections in the 0.2 line

The 0.2.0 line changes six behaviours; each is pinned by a test in
`tests/repair.rs`:

1. **Sensors that cannot contribute are left out of the fusion.** A sensor
   with a zero, negative or non-finite weight, or with a non-finite
   corrected value, is excluded from the fusion. Before, a zero weight made
   the weights sum to zero and the fused value came out NaN, and a NaN
   reading poisoned the whole signal.
2. **`confidence` is the weighted mean of the sensor confidences.** It was
   `sum(confidence * weight) / count`, which shrank as the weights grew and
   could exceed 1. It is now a weighted mean of the confidences, so it
   stays in `0..=1` and does not fall when a sensor is given more weight.
3. **`agreement()` is NaN when no sensor is usable.** It was 1.0 — full
   agreement — when there was nothing to agree about. NaN means "not known".
4. **`record()` fills `history()`.** `history()` was always empty, because
   nothing ever pushed to it. `record()` reads and keeps the fused signal;
   the last 1000 are kept, and a result with no sources is not kept.
5. **`update()` and `add_sensor()` answer `bool`.** `update()` refuses a
   non-finite value or a confidence outside `0..=1` and returns false;
   `add_sensor()` refuses a second sensor with the same id.
6. **The fusion is scaled before it is summed.** The weights are divided by
   the largest weight first, so the sums cannot overflow. The result is the
   same number, but it no longer overflows on extreme weights.

## Theory

Let $ S = \{s_1, s_2, \ldots, s_n\} $ be the set of sensors, each with:
- `id`: unique identifier
- `value`: raw sensor reading
- `confidence`: [0, 1] measure of reliability
- `weight`: scalar multiplier for influence
- `bias`: offset correction
- `timestamp`: time of reading
- `active`: boolean flag

Let $ \mathcal{U} \subseteq S $ be the subset of sensors that take part: active, with
`confidence > threshold`, with a positive finite `weight`, and with a finite
`value + bias`. A sensor that fails any of those tests is left out of the
fusion rather than allowed to spoil it.

Write $ w_s = s.weight / \max_{s' \in \mathcal{U}} s.weight $, the weight scaled by
the largest weight. The common factor cancels in every ratio below, so this
is the same number as the unscaled formula, but the sums cannot overflow.

The fused signal $ F $ is defined as:

$$
F.value = \frac{\sum_{s \in \mathcal{U}} (s.value + s.bias) \cdot s.confidence \cdot w_s}{\sum_{s \in \mathcal{U}} s.confidence \cdot w_s}
$$

$$
F.variance = \frac{\sum_{s \in \mathcal{U}} s.confidence \cdot w_s \cdot (s.value + s.bias - F.value)^2}{\sum_{s \in \mathcal{U}} s.confidence \cdot w_s}
$$

$$
F.confidence = \frac{\sum_{s \in \mathcal{U}} s.confidence \cdot w_s}{\sum_{s \in \mathcal{U}} w_s}
$$

$F.confidence$ is the weighted mean of the sensor confidences: it lies in
`0..=1`, and it does not shrink when a sensor is given more weight.

$$
F.timestamp = \max_{s \in \mathcal{U}} s.timestamp
$$

$$
F.source_count = |\mathcal{U}|
$$

If $ \mathcal{U} = \emptyset $, then:
- $ F.value = 0.0 $
- $ F.confidence = 0.0 $
- $ F.variance = \infty $
- $ F.source_count = 0 $

The agreement metric $ A $ is defined over the corrected values
$ s.value + s.bias $:

$$
A = \frac{1}{1 + \frac{\max(\mathcal{U}) - \min(\mathcal{U})}{\max(1, |\text{mean}(\mathcal{U})|)}}
$$

If $ \mathcal{U} = \emptyset $, then $ A $ is NaN: there is nothing to agree
about, so agreement is not known. If the usable sensors all give the same
value the range is 0 and $ A = 1.0 $.

**Proved**: All formulas match the code exactly.  
**Tested-on-sweep**: Variance, agreement, weighted average, confidence.  
**Believed**: No overflow or underflow in typical use cases; the weights are
scaled by the largest weight, so the sums cannot overflow.

## Worked examples

```rust
use flux_perception::Engine;

let mut engine = Engine::new(0.1);
engine.add_sensor(1, 1.0, 0.0);
engine.add_sensor(2, 1.0, 0.0);
engine.update(1, 10.0, 1.0, 1);
engine.update(2, 20.0, 1.0, 1);
let fused = engine.read();
assert_eq!(fused.value, 15.0);
assert_eq!(fused.source_count, 2);
```

```rust
use flux_perception::Engine;

let mut engine = Engine::new(0.1);
engine.add_sensor(1, 3.0, 0.0);
engine.add_sensor(2, 1.0, 0.0);
engine.update(1, 10.0, 1.0, 1);
engine.update(2, 22.0, 1.0, 1);
let fused = engine.read();
assert_eq!(fused.value, 13.0);
```

```rust
use flux_perception::Engine;

let mut engine = Engine::new(0.1);
engine.add_sensor(1, 1.0, 5.0);
engine.add_sensor(2, 1.0, 0.0);
engine.update(1, 10.0, 1.0, 1);
engine.update(2, 20.0, 1.0, 1);
let fused = engine.read();
assert_eq!(fused.value, 17.5);
```

```rust
use flux_perception::Engine;

let mut engine = Engine::new(0.1); // confidence threshold

// Add sensors with different weights
engine.add_sensor(1, 1.0, 0.0);  // high-weight primary
engine.add_sensor(2, 0.5, 0.0);  // lower-weight secondary

// Feed readings
engine.update(1, 42.0, 0.95, 100);
engine.update(2, 44.0, 0.70, 100);

// Read fused signal
let fused = engine.record(); // read() does the same without keeping it
println!("Value: {:.1}, Confidence: {:.2}", fused.value, fused.confidence);
println!("Agreement: {:.2}", engine.agreement());

// Calibrate a sensor
engine.calibrate(2, -2.0); // correct systematic bias
engine.deactivate(1);       // ignore a faulty sensor
```

## API guide

```toml
flux-perception = "0.2"
```

### `Engine`

```text
pub struct Engine {
    sensors: Vec<Sensor>,
    history: Vec<FusedSignal>,
    threshold: f64,
}

impl Engine {
    pub fn new(threshold: f64) -> Self;
    pub fn add_sensor(&mut self, id: u8, weight: f64, bias: f64) -> bool;
    pub fn find_sensor(&self, id: u8) -> Option<&Sensor>;
    pub fn update(&mut self, sensor_id: u8, value: f64, confidence: f64, now: u64) -> bool;
    pub fn read(&self) -> FusedSignal;
    pub fn record(&mut self) -> FusedSignal;
    pub fn history(&self, n: usize) -> Vec<&FusedSignal>;
    pub fn agreement(&self) -> f64;
    pub fn deactivate(&mut self, id: u8);
    pub fn calibrate(&mut self, id: u8, bias: f64);
}
```

### `Sensor`

```text
pub struct Sensor {
    pub id: u8,
    pub value: f64,
    pub confidence: f64,
    pub weight: f64,
    pub bias: f64,
    pub timestamp: u64,
    pub active: bool,
}
```

### `FusedSignal`

```text
pub struct FusedSignal {
    pub value: f64,
    pub confidence: f64,
    pub variance: f64,
    pub source_count: u8,
    pub timestamp: u64,
}
```

**Cost**: `read()` and `agreement()` are O(n) in sensors.  
**Failure mode**: `update()` and `add_sensor()` answer `bool`; a refused
reading leaves the sensor out of the fusion until its next good reading.
`deactivate` and `calibrate` ignore an id that is not in the engine.  
**NaN handling**: A non-finite reading is refused by `update()` and kept out
of the fusion; `agreement()` is NaN when there is no usable sensor, meaning
"not known" rather than "in perfect agreement".

## Honest limitations

- No support for sensor type discrimination or dynamic weight adjustment.
- No support for time-based decay or exponential smoothing.
- No support for multi-dimensional signals or vector fusion.
- No support for asynchronous sensor updates or batching.
- No support for sensor failure detection or recovery.
- No support for non-linear sensor models or calibration curves.
- No support for sensor-specific noise models or uncertainty propagation.

## References

- **Author**: SuperInstance
- **Title**: FLUX Perception Engine
- **Year**: 2026

## Not this? Look next

- [`sensor-fusion`](https://crates.io/crates/sensor-fusion) — Similar weighted average but no bias or confidence thresholding.
- [`filter-rs`](https://crates.io/crates/filter-rs) — Provides Kalman filtering, not simple weighted fusion.

## Goes with

None of these depend on this crate; you pass the numbers across yourself.

- [newest-only](https://github.com/SuperInstance/newest-only): keeps only readings that are recent enough.
- [flux-compass](https://github.com/SuperInstance/flux-compass): heading and direction. Don't average headings
  here: 359 and 1 degrees would come out as 180.
- [flux-trust](https://github.com/SuperInstance/flux-trust): a trust score per source, which can serve as `weight`.
- [grand-pattern-rs](https://github.com/SuperInstance/grand-pattern-rs): tells you when the combined value is unusual.

## Help improve / expand

- Add invariant test for `update()` with a confidence outside `0..=1`.
- Add test for `update()` with `timestamp` overflow.
- Add test for `calibrate()` with `bias` outside normal range.
- Add test for `deactivate()` with `id` not in sensors.
- Add test for the 1000-entry `history()` limit.
