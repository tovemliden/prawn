//! Time one serialized display list (`DisplayList.to_bytes()`) per kernel
//! variant, in Rust only (no Python, no target copies): a profiling aid for
//! the SIMD kernels.
//!
//! ```sh
//! cargo run --release --example render_dl -- FILE.dl [WIDTH HEIGHT] [--threads N] [--repeat N] [--kernel NAME]
//! ```

use prawn_rs::dl::DisplayList;
use prawn_rs::kernels::Variant;
use prawn_rs::render::Options;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let mut file = None;
    let mut size = Vec::new();
    let mut threads = 0usize;
    let mut repeat = 5usize;
    let mut only: Option<String> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--threads" => threads = args.next().and_then(|v| v.parse().ok()).unwrap_or(0),
            "--repeat" => repeat = args.next().and_then(|v| v.parse().ok()).unwrap_or(5),
            "--kernel" => only = args.next(),
            _ if file.is_none() => file = Some(a),
            _ => size.push(a.parse::<usize>().expect("WIDTH HEIGHT")),
        }
    }
    let file = file.expect("usage: render_dl FILE.dl [WIDTH HEIGHT] [--threads N]");
    let bytes = std::fs::read(&file).expect("read display list");
    let dl = DisplayList::from_bytes(&bytes).expect("valid display list");
    let (w, h) = match size[..] {
        [w, h] => (w, h),
        _ => (
            dl.header.width.ceil() as usize,
            dl.header.height.ceil() as usize,
        ),
    };
    let opts = Options {
        antialias: true,
        threads,
    };
    let mut reference: Option<Vec<u8>> = None;
    for &v in Variant::ALL {
        if !v.supported() || only.as_deref().is_some_and(|o| o != v.name()) {
            continue;
        }
        let mut best = f64::INFINITY;
        let mut out = Vec::new();
        for _ in 0..repeat {
            let mut px = vec![0u8; 4 * w * h];
            let t = Instant::now();
            v.render(&dl, &mut px, w, h, opts).expect("render");
            best = best.min(t.elapsed().as_secs_f64());
            out = px;
        }
        let same = match &reference {
            None => {
                reference = Some(out);
                "-".to_string()
            }
            Some(r) => (r == &out).to_string(),
        };
        println!(
            "{file} {:<8} best {:9.3} ms  identical to first: {same}",
            v.name(),
            best * 1e3
        );
    }
}
