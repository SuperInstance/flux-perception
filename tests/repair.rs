use flux_perception::Engine;

#[test]
fn zero_weight_and_nan_readings_are_left_out() {
    let mut e = Engine::new(0.1);
    e.add_sensor(1, 0.0, 0.0);
    e.update(1, 5.0, 0.9, 1);
    let f = e.read();
    assert_eq!((f.source_count, f.value, f.confidence), (0, 0.0, 0.0));
    e.add_sensor(2, 1.0, 0.0);
    e.add_sensor(3, 1.0, 0.0);
    e.update(2, f64::NAN, 0.9, 2);
    e.update(3, 4.0, 0.9, 2);
    assert_eq!((e.read().value, e.read().source_count), (4.0, 1));
}

#[test]
fn confidence_does_not_shrink_with_the_weight() {
    let mut e = Engine::new(0.1);
    e.add_sensor(1, 0.5, 0.0);
    e.update(1, 5.0, 0.95, 1);
    assert!((e.read().confidence - 0.95).abs() < 1e-12);
}

#[test]
fn no_sources_is_not_full_agreement() {
    assert!(Engine::new(0.1).agreement().is_nan());
}

// Weighted mean, variance and confidence against a plain sum, seeded.
#[test]
fn matches_a_plain_computation() {
    let mut seed = 7u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 40) as f64 / (1u64 << 24) as f64
    };
    for _ in 0..500 {
        let mut e = Engine::new(0.2);
        let mut used = Vec::new();
        for id in 0..(1 + (next() * 6.0) as u8) {
            let (w, v, c) = (next() * 3.0, next() * 100.0 - 50.0, next());
            e.add_sensor(id, w, 1.0);
            e.update(id, v, c, 1);
            if c > 0.2 && w > 0.0 {
                used.push((w, v + 1.0, c));
            }
        }
        let f = e.read();
        if used.is_empty() {
            assert_eq!(f.source_count, 0);
            continue;
        }
        let total: f64 = used.iter().map(|u| u.0 * u.2).sum();
        let mean: f64 = used.iter().map(|u| u.0 * u.2 * u.1).sum::<f64>() / total;
        let var: f64 = used
            .iter()
            .map(|u| u.0 * u.2 * (u.1 - mean).powi(2))
            .sum::<f64>()
            / total;
        let conf = total / used.iter().map(|u| u.0).sum::<f64>();
        assert!((f.value - mean).abs() < 1e-9);
        assert!((f.variance - var).abs() < 1e-8);
        assert!((f.confidence - conf).abs() < 1e-9);
    }
}

#[test]
fn record_fills_the_history() {
    let mut e = Engine::new(0.1);
    e.add_sensor(1, 1.0, 0.0);
    e.record();
    assert!(e.history(5).is_empty());
    e.update(1, 3.0, 0.9, 1);
    e.record();
    assert_eq!(e.history(5)[0].value, 3.0);
}
