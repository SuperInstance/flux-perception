use flux_perception::*;

#[test]
fn test_empty_engine_returns_zero_values() {
    let engine = Engine::new(0.1);
    let fused = engine.read();
    assert_eq!(fused.value, 0.0);
    assert_eq!(fused.confidence, 0.0);
    assert!(fused.variance.is_infinite());
    assert_eq!(fused.source_count, 0);
}

#[test]
fn test_single_sensor_weighted_average() {
    let mut engine = Engine::new(0.1);
    engine.add_sensor(1, 1.0, 0.0);
    engine.update(1, 10.0, 1.0, 1);
    let fused = engine.read();
    assert_eq!(fused.value, 10.0);
    assert_eq!(fused.source_count, 1);
}

#[test]
fn test_two_sensors_weighted_average() {
    let mut engine = Engine::new(0.1);
    engine.add_sensor(1, 1.0, 0.0);
    engine.add_sensor(2, 1.0, 0.0);
    engine.update(1, 10.0, 1.0, 1);
    engine.update(2, 20.0, 1.0, 1);
    let fused = engine.read();
    assert_eq!(fused.value, 15.0);
    assert_eq!(fused.source_count, 2);
}

#[test]
fn test_confidence_weighted_average() {
    let mut engine = Engine::new(0.1);
    engine.add_sensor(1, 1.0, 0.0);
    engine.add_sensor(2, 1.0, 0.0);
    engine.update(1, 10.0, 0.8, 1);
    engine.update(2, 20.0, 0.2, 1);
    let fused = engine.read();
    assert!((fused.value - 12.0).abs() < 1e-9);
}

#[test]
fn test_bias_correction() {
    let mut engine = Engine::new(0.1);
    engine.add_sensor(1, 1.0, 5.0);
    engine.add_sensor(2, 1.0, 0.0);
    engine.update(1, 10.0, 1.0, 1);
    engine.update(2, 20.0, 1.0, 1);
    let fused = engine.read();
    assert_eq!(fused.value, 17.5);
}

#[test]
fn test_agreement_perfect_match() {
    let mut engine = Engine::new(0.1);
    engine.add_sensor(1, 1.0, 0.0);
    engine.add_sensor(2, 1.0, 0.0);
    engine.update(1, 10.0, 0.9, 1);
    engine.update(2, 10.0, 0.9, 1);
    assert_eq!(engine.agreement(), 1.0);
}

#[test]
fn test_agreement_low_agreement() {
    let mut engine = Engine::new(0.1);
    engine.add_sensor(1, 1.0, 0.0);
    engine.add_sensor(2, 1.0, 0.0);
    engine.update(1, 0.0, 0.9, 1);
    engine.update(2, 100.0, 0.9, 1);
    assert!(engine.agreement() < 0.5);
}

#[test]
fn test_variance_calculation() {
    let mut engine = Engine::new(0.1);
    engine.add_sensor(1, 1.0, 0.0);
    engine.add_sensor(2, 1.0, 0.0);
    engine.update(1, 0.0, 1.0, 1);
    engine.update(2, 10.0, 1.0, 1);
    let fused = engine.read();
    assert!((fused.variance - 25.0).abs() < 1e-9);
}

#[test]
fn test_variance_zero_when_all_same() {
    let mut engine = Engine::new(0.1);
    engine.add_sensor(1, 1.0, 0.0);
    engine.add_sensor(2, 1.0, 0.0);
    engine.update(1, 10.0, 1.0, 1);
    engine.update(2, 10.0, 1.0, 1);
    let fused = engine.read();
    assert!((fused.variance - 0.0).abs() < 1e-9);
}

#[test]
fn test_confidence_field_matches_weighted_average() {
    let mut engine = Engine::new(0.1);
    engine.add_sensor(1, 1.0, 0.0);
    engine.add_sensor(2, 1.0, 0.0);
    engine.update(1, 10.0, 1.0, 1);
    engine.update(2, 20.0, 0.5, 1);
    let fused = engine.read();
    assert!((fused.confidence - 0.75).abs() < 1e-9);
}
