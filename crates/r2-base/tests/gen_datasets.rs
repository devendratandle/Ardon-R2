// Regenerates the `.r2d` binary dataset files from the current
// (inline or already-loaded) dataset functions in r2-base.
//
// Run with:
//   cargo test -p r2-base --release --test gen_datasets -- --ignored
//
// The test is `#[ignore]` so it does not run by default; it is a
// one-shot generator, not part of the regular test suite.

use r2_base::{iris, mtcars, airquality, tooth_growth, faithful};
use r2_base::r2d::write_r2d;
use r2_types::RVal;

fn dump(name: &str, v: RVal) {
    let df = match v {
        RVal::DataFrame(d) => d,
        _ => panic!("{}: not a data.frame", name),
    };
    let bytes = write_r2d(&df);
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("datasets")
        .join(format!("{}.r2d", name));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, &bytes).unwrap();
    eprintln!("wrote {} ({} bytes)", path.display(), bytes.len());
}

#[test]
#[ignore]
fn generate_all() {
    dump("iris", iris());
    dump("mtcars", mtcars());
    dump("airquality", airquality());
    dump("tooth_growth", tooth_growth());
    dump("faithful", faithful());
}

/// Rebuild datasets from R's own copies. R writes each as a CSV whose
/// header names each column with its R class (`Ozone:integer`), doubles at
/// 17 significant digits, `NA` for missing:
///   Rscript -e 'd <- airquality; ...'  (see the CHANGELOG entry of 2026-11-29)
/// Run: R2_FROM_R_DIR=<dir> cargo test -p r2-base --release --test gen_datasets import_from_r -- --ignored
#[test]
#[ignore]
fn import_from_r() {
    use r2_types::{Attrs, DataFrame};
    use std::sync::Arc;
    let dir = std::env::var("R2_FROM_R_DIR").expect("set R2_FROM_R_DIR to the folder of R's CSVs");
    for name in ["airquality", "faithful"] {
        let text = std::fs::read_to_string(std::path::Path::new(&dir).join(format!("{name}.csv"))).unwrap();
        let mut lines = text.lines();
        let header: Vec<(String, String)> = lines.next().unwrap().split(',')
            .map(|h| { let (n, t) = h.split_once(':').unwrap(); (n.to_string(), t.to_string()) }).collect();
        let rows: Vec<Vec<&str>> = lines.filter(|l| !l.is_empty()).map(|l| l.split(',').collect()).collect();
        let columns = header.iter().enumerate().map(|(j, (n, t))| {
            let cells = rows.iter().map(|r| r[j]);
            let col = if t == "integer" {
                RVal::Integer(cells.map(|c| if c == "NA" { None } else { Some(c.parse::<i32>().unwrap()) }).collect::<Vec<_>>().into(), Attrs::default())
            } else {
                RVal::Numeric(cells.map(|c| if c == "NA" { None } else { Some(c.parse::<f64>().unwrap()) }).collect::<Vec<_>>().into(), Attrs::default())
            };
            (Arc::from(n.as_str()), col)
        }).collect();
        dump(name, RVal::DataFrame(DataFrame { columns, row_names: None }));
    }
}
