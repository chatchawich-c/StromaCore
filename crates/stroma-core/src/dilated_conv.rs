pub const KERNEL_LEN: usize = 9;
pub const NUM_KERNELS: usize = 84;

pub struct DilatedKernelBank {
    pub kernels: [[i8; KERNEL_LEN]; NUM_KERNELS],
}

impl DilatedKernelBank {
    pub const fn default_84() -> Self {
        let mut kernels = [[-1i8; KERNEL_LEN]; NUM_KERNELS];
        let mut idx = 0usize;
        let mut a = 0usize;
        while a < 7 {
            let mut b = a + 1;
            while b < 8 {
                let mut c = b + 1;
                while c < 9 {
                    kernels[idx][a] = 2;
                    kernels[idx][b] = 2;
                    kernels[idx][c] = 2;
                    idx += 1;
                    c += 1;
                }
                b += 1;
            }
            a += 1;
        }
        Self { kernels }
    }

    pub fn ppv_at(
        &self,
        series: &[f32],
        t: usize,
        dilation: usize,
        window: usize,
        out: &mut [f32; NUM_KERNELS],
    ) {
        let span = (KERNEL_LEN - 1) * dilation;
        for (j, w) in self.kernels.iter().enumerate() {
            let mut pos = 0usize;
            let mut count = 0usize;
            let start = t.saturating_sub(window.saturating_sub(1));
            for u in start..=t {
                if u >= span && u < series.len() {
                    let mut acc = 0.0f32;
                    for (l, &wl) in w.iter().enumerate() {
                        acc += (wl as f32) * series[u - dilation * l];
                    }
                    if acc > 0.0 {
                        pos += 1;
                    }
                    count += 1;
                }
            }
            out[j] = if count == 0 {
                0.0
            } else {
                pos as f32 / count as f32
            };
        }
    }
}
