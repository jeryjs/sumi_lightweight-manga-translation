//! Sumi glue (not vendored): rasterise a closed path (a balloon room from `rooms`) into one
//! horizontal span per pixel row, for the letterer's row-span shapes (E3).

use kurbo::{BezPath, ParamCurve, PathSeg, Shape};

/// `(y0, rows)`: row `y0 + i` is inside the path over `[l, r)` (its longest run of pixel centres,
/// even-odd rule); `None` = no inside pixel. Curves are sampled in 8 steps.
/// Per-row usable span `[l, r)`; `None` = no inside pixel on that row.
pub type Spans = Vec<Option<(i32, i32)>>;

pub fn row_spans(path: &BezPath) -> Option<(i32, Spans)> {
    let mut edges: Vec<((f64, f64), (f64, f64))> = Vec::new();
    for seg in path.segments() {
        let n = if matches!(seg, PathSeg::Line(_)) {
            1
        } else {
            8
        };
        let mut p = seg.eval(0.0);
        for k in 1..=n {
            let q = seg.eval(f64::from(k) / f64::from(n));
            edges.push(((p.x, p.y), (q.x, q.y)));
            p = q;
        }
    }
    if edges.is_empty() {
        return None;
    }
    let bb = path.bounding_box();
    let (y0, y1) = (bb.y0.floor() as i32, bb.y1.ceil() as i32);
    let rows = (y0..y1)
        .map(|y| {
            let yc = f64::from(y) + 0.5;
            let mut xs: Vec<f64> = edges
                .iter()
                .filter(|&&((_, ay), (_, by))| (ay <= yc) != (by <= yc))
                .map(|&((ax, ay), (bx, by))| ax + (yc - ay) * (bx - ax) / (by - ay))
                .collect();
            xs.sort_by(f64::total_cmp);
            xs.as_chunks::<2>()
                .0
                .iter()
                .map(|c| ((c[0] - 0.5).ceil() as i32, (c[1] - 0.5).ceil() as i32))
                .filter(|(l, r)| r > l)
                .max_by_key(|(l, r)| r - l)
        })
        .collect();
    Some((y0, rows))
}

#[cfg(test)]
mod tests {
    use kurbo::BezPath;

    #[test]
    fn closed_square_fills_its_rows() {
        let mut p = BezPath::new();
        p.move_to((10.0, 20.0));
        p.line_to((30.0, 20.0));
        p.line_to((30.0, 25.0));
        p.line_to((10.0, 25.0));
        p.close_path();
        let (y0, rows) = super::row_spans(&p).unwrap();
        assert_eq!(y0, 20);
        assert_eq!(rows, vec![Some((10, 30)); 5]);
    }
}
