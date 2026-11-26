pub fn sparse_gate_weights(gains: &[f64], lambda: f64, out: &mut [f64]) {
    let mut sum = 0.0;
    for (g, v) in gains.iter().zip(out.iter_mut()) {
        *v = if *g > lambda { *g - lambda } else { 0.0 };
        sum += *v;
    }
    if sum > 1e-12 {
        for v in out.iter_mut() {
            *v /= sum;
        }
    }
}

pub fn apply_gate(x: &[f64], mask: &[f64], out: &mut [f64]) {
    for ((&xi, &mi), oi) in x.iter().zip(mask.iter()).zip(out.iter_mut()) {
        *oi = xi * mi;
    }
}
