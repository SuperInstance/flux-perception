//! Three depth sounders; the third slowly drifts away from the others.
use flux_perception::Engine;

fn main() {
    let mut engine = Engine::new(0.2);
    for id in 1..=3 {
        engine.add_sensor(id, 1.0, 0.0);
    }
    println!("time  depth  agreement");
    for time in 0..6u64 {
        engine.update(1, 4.0, 0.9, time);
        engine.update(2, 4.1, 0.9, time);
        engine.update(3, 4.0 + time as f64 * 0.8, 0.9, time);
        let depth = engine.record();
        println!("{time:>4}  {:>5.2}  {:.2}", depth.value, engine.agreement());
        if engine.agreement() < 0.6 {
            println!("      the sounders disagree: leaving out number 3");
            engine.deactivate(3);
        }
    }
    println!("kept {} results", engine.history(100).len());
}
