//! Left-to-right reading order for pages in es/fr/pt/ru/ko (D49). Koharu's order (vendored in
//! sumi-koharu) reads Japanese: rows top to bottom, columns right to left. Western comics and
//! Korean webtoons read columns left to right. The engine keeps Koharu's order for ja/zh and
//! reorders only the lines it sends to the translator for a left-to-right page.

/// Positions of `boxes` ([x1, y1, x2, y2]) in left-to-right reading order: split at gaps into
/// rows read top to bottom, or else columns read left to right, each part the same way; where
/// no gap separates them, by centre (top first, then left).
pub fn ltr(boxes: &[[i32; 4]]) -> Vec<usize> {
    cut(boxes, (0..boxes.len()).collect())
}

fn cut(boxes: &[[i32; 4]], items: Vec<usize>) -> Vec<usize> {
    if items.len() < 2 {
        return items;
    }
    for axis in [1, 0] {
        let parts = split(boxes, &items, axis);
        if parts.len() > 1 {
            return parts.into_iter().flat_map(|p| cut(boxes, p)).collect();
        }
    }
    let mut items = items;
    items.sort_by_key(|&i| {
        let b = boxes[i];
        (b[1] + b[3], b[0] + b[2])
    });
    items
}

/// `items` in groups whose extents along `axis` (0 = x, 1 = y) chain into one, in order.
fn split(boxes: &[[i32; 4]], items: &[usize], axis: usize) -> Vec<Vec<usize>> {
    let mut sorted = items.to_vec();
    sorted.sort_by_key(|&i| boxes[i][axis]);
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut end = i32::MIN;
    for i in sorted {
        let (start, stop) = (boxes[i][axis], boxes[i][axis + 2]);
        match groups.last_mut() {
            Some(g) if start < end => g.push(i),
            _ => groups.push(vec![i]),
        }
        end = end.max(stop);
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_then_left_to_right() {
        // two balloons side by side in a top row, one wide caption below
        let b = [[600, 10, 900, 100], [50, 20, 350, 110], [40, 300, 900, 380]];
        assert_eq!(ltr(&b), vec![1, 0, 2]);
    }

    #[test]
    fn columns_left_to_right_when_no_row_gap() {
        // a tall left column beside two stacked right balloons
        let b = [[500, 0, 800, 100], [0, 0, 300, 500], [500, 200, 800, 300]];
        assert_eq!(ltr(&b), vec![1, 0, 2]);
    }

    #[test]
    fn overlapping_boxes_fall_back_to_centres() {
        let b = [[100, 100, 300, 300], [0, 0, 250, 250]];
        assert_eq!(ltr(&b), vec![1, 0]);
    }
}
