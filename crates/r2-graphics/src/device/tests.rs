use super::*;

#[test]
fn fresh_device_has_no_plot() {
    // Tests share thread-local state — explicitly reset first.
    dev_off();
    assert!(!current_has_plot());
}

#[test]
fn begin_plot_sets_has_plot_true_and_returns_full_canvas_by_default() {
    dev_off();
    let (x, y, w, h) = begin_plot();
    assert!(current_has_plot());
    assert_eq!((x, y), (0.0, 0.0));
    assert!(w > 0.0 && h > 0.0);
}

#[test]
fn append_errors_when_no_plot_open() {
    dev_off();
    let r = append_svg("<circle cx=\"1\" cy=\"2\" r=\"3\"/>");
    assert!(r.is_err());
}

#[test]
fn mfrow_2x2_advances_through_four_panels_then_wraps() {
    dev_off();
    with_device(|d| d.params.mfrow = Some((2, 2)));
    let r0 = begin_plot();
    let r1 = begin_plot();
    let r2 = begin_plot();
    let r3 = begin_plot();
    let r4 = begin_plot();
    // Row-major fill: (0,0), (0,c), (r,0), (r,c), then back to (0,0).
    assert_eq!((r0.0, r0.1), (0.0, 0.0));
    assert_eq!((r1.0, r1.1), (300.0, 0.0));
    assert_eq!((r2.0, r2.1), (0.0, 200.0));
    assert_eq!((r3.0, r3.1), (300.0, 200.0));
    assert_eq!((r4.0, r4.1), (0.0, 0.0));
    dev_off();
}
