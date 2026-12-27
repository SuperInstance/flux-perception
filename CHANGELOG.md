# Changelog

## 0.2.0

- Sensors with zero, negative or non-finite weight, and non-finite readings, are left out. Before, the result could be NaN.
- `confidence` is the weighted mean of the sensor confidences; the weight no longer scales it.
- `agreement()` is NaN when no sensor is usable.
- New `record()` fills `history()`, which was always empty.
- `update`, `add_sensor` return `bool`; a second sensor with the same id is refused.
