use exactcover::{Coverage, Window};
use std::{fs, hint::black_box, time::Instant};

struct Rd<'a>(&'a [u8], usize);
impl Rd<'_> {
    fn u32(&mut self) -> usize { let v = u32::from_le_bytes(self.0[self.1..self.1+4].try_into().unwrap()); self.1 += 4; v as usize }
    fn f64(&mut self) -> f64 { let v = f64::from_le_bytes(self.0[self.1..self.1+8].try_into().unwrap()); self.1 += 8; v }
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let buf = fs::read(&a[1]).unwrap();
    let outdir = &a[2];
    let mut r = Rd(&buf, 0);
    let ncases = r.u32();
    println!("[");
    for ci in 0..ncases {
        let (w, h, np) = (r.u32(), r.u32(), r.u32());
        let polys: Vec<Vec<Vec<[f64; 2]>>> = (0..np).map(|_| {
            (0..r.u32()).map(|_| (0..r.u32()).map(|_| [r.f64(), r.f64()]).collect()).collect()
        }).collect();
        let win = Window::new(0, 0, w, h);
        let cov = Coverage::rasterize(&polys, &[], &[], win).unwrap();
        let mut out = Vec::with_capacity(w * h * 8);
        for row in 0..h { for col in 0..w { out.extend_from_slice(&cov.at(col, row).to_le_bytes()); } }
        fs::write(format!("{outdir}/case{ci}.f64"), out).unwrap();
        for _ in 0..2 { black_box(Coverage::rasterize(&polys, &[], &[], win).unwrap()); }
        let mut best = f64::MAX;
        for _ in 0..7 {
            let t = Instant::now();
            for _ in 0..3 { black_box(Coverage::rasterize(black_box(&polys), &[], &[], win).unwrap()); }
            best = best.min(t.elapsed().as_secs_f64() / 3.0);
        }
        println!("  {{\"case\": {ci}, \"us\": {:.0}}}{}", best * 1e6, if ci + 1 < ncases { "," } else { "" });
    }
    println!("]");
}
