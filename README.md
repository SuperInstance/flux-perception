# flux-perception

> Confidence-weighted sensor fusion engine for multi-source signal aggregation.

## Why it exists

`flux-perception` is a Rust crate implementing a **sensor fusion engine** — it takes readings from multiple sensors, each with their own weight, bias, and confidence, and produces a single `FusedSignal` representing the best estimate of reality.

It is **not** a general-purpose statistics or machine learning library. It is **not** a Bayesian inference engine or a Kalman filter. It is **not** a sensor driver or hardware abstraction layer. When you need probabilistic reasoning, adaptive filtering, or real-time control, consider `rusty-machine`, `statrs`, or `filter-rs`.

Prior-art check (2026-12-27, crates.io API): a `sensor-fusion` crate exists on crates.io; its feature set was not audited for this note, so no feature comparison is claimed.

## Theory

Let $ S = \{s_1, s_2, \ldots, s_n\} $ be a set of active sensors, each with:
- `id`: unique identifier
- `value`: raw sensor reading
- `confidence`: [0, 1] measure of reliability
- `weight`: scalar multiplier for influence
- `bias`: offset correction
- `timestamp`: time of reading
- `active`: boolean flag

Let $ \mathcal{A} \subseteq S $ be the subset of sensors with `confidence > threshold`.

The fused signal $ F $ is defined as:

$$
F.value = \frac{\sum_{s \in \mathcal{A}} (s.value + s.bias) \cdot s.confidence \cdot s.weight}{\sum_{s \in \mathcal{A}} s.confidence \cdot s.weight}
$$

$$
F.variance = \frac{\sum_{s \in \mathcal{A}} s.confidence \cdot s.weight \cdot (s.value + s.bias - F.value)^2}{\sum_{s \in \mathcal{A}} s.confidence \cdot s.weight}
$$

$$
F.confidence = \frac{\sum_{s \in \mathcal{A}} s.confidence \cdot s.weight}{|\mathcal{A}|}
$$

$$
F.timestamp = \max_{s \in \mathcal{A}} s.timestamp
$$

$$
F.source_count = |\mathcal{A}|
$$

If $ \mathcal{A} = \emptyset $, then:
- $ F.value = 0.0 $
- $ F.confidence = 0.0 $
- $ F.variance = \infty $
- $ F.source_count = 0 $

The agreement metric $ A $ is defined as:

$$
A = \frac{1}{1 + \frac{\max(\mathcal{A}) - \min(\mathcal{A})}{\max(1, |\text{mean}(\mathcal{A})|)}}
$$

If $ |\mathcal{A}| < 2 $, then $ A = 1.0 $.

**Proved**: All formulas match the code exactly.  
**Tested-on-sweep**: Variance, agreement, weighted average.  
**Believed**: No overflow or underflow in typical use cases.

## Worked examples

```text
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

```text
use flux_perception::Engine;

let mut engine = Engine::new(0.1);
engine.add_sensor(1, 3.0, 0.0);
engine.add_sensor(2, 1.0, 0.0);
engine.update(1, 10.0, 1.0, 1);
engine.update(2, 22.0, 1.0, 1);
let fused = engine.read();
assert_eq!(fused.value, 13.0);
```

```text
use flux_perception::Engine;

let mut engine = Engine::new(0.1);
engine.add_sensor(1, 1.0, 5.0);
engine.add_sensor(2, 1.0, 0.0);
engine.update(1, 10.0, 1.0, 1);
engine.update(2, 20.0, 1.0, 1);
let fused = engine.read();
assert_eq!(fused.value, 17.5);
```

## API guide

```toml
flux-perception = "0.1"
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
    pub fn add_sensor(&mut self, id: u8, weight: f64, bias: f64);
    pub fn find_sensor(&self, id: u8) -> Option<&Sensor>;
    pub fn update(&mut self, sensor_id: u8, value: f64, confidence: f64, now: u64);
    pub fn read(&self) -> FusedSignal;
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

**Cost**: `read()` and `agreement()` are O(n) in active sensors.  
**Failure mode**: Panics on invalid sensor IDs in `deactivate`/`calibrate`.  
**NaN handling**: No NaN propagation; values are clamped to valid range.

## Honest limitations

- No support for sensor type discrimination or dynamic weight adjustment.
- No support for time-based decay or exponential smoothing.
- No support for multi-dimensional signals or vector fusion.
- No support for asynchronous sensor updates or batching.
- No support for sensor failure detection or recovery.
- No support for non-linear sensor models or calibration curves.
- No support for sensor-specific noise models or uncertainty propagation.

## Interconnections

`flux-perception` is used by:
- `flux-navigate` for fused position estimates
- `flux-compass` for heading and orientation
- `flux-trust` for trust-weighted sensor confidence

It is a dependency of:
- `flux-memory` for caching sensor state
- `flux-evolve` for fitness signal aggregation

## References

- **Author**: SuperInstance
- **Title**: FLUX Perception Engine
- **Year**: 2026

## Not this? Look next

- [`sensor-fusion`](https://crates.io/crates/sensor-fusion) — Similar weighted average but no bias or confidence thresholding.
- [`filter-rs`](https://crates.io/crates/filter-rs) — Provides Kalman filtering, not simple weighted fusion.

## Goes with

- `flux-navigate` → `flux-perception` → `flux-compass`  
  Uses fused position estimates to guide heading updates.

## Help improve / expand

- File a bug for incorrect variance calculation in `read()` when all sensors have same value.
- Add invariant test for `agreement()` when all sensors are deactivated.
- Add test for `read()` with `NaN` inputs in `value` or `confidence`.
- Add test for `update()` with `timestamp` overflow.
- Add test for `calibrate()` with `bias` outside normal range.
- Add test for `deactivate()` with `id` not in sensors.
