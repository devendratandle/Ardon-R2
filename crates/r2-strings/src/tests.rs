use super::*;

fn ch(s: &str) -> RVal { RVal::Character(vec![Some(Arc::from(s))].into(), Attrs::default()) }
fn chs(v: &[&str]) -> RVal {
    RVal::Character(v.iter().map(|s| Some(Arc::from(*s))).collect(), Attrs::default())
}
fn evarg(v: RVal) -> EvalArg { EvalArg { name: None, value: v } }
fn evarg_named(name: &str, v: RVal) -> EvalArg {
    EvalArg { name: Some(Arc::from(name)), value: v }
}

fn num(v: &[f64]) -> RVal { RVal::Numeric(v.iter().map(|x| Some(*x)).collect::<Vec<_>>().into(), Attrs::default()) }
fn sp(args: Vec<RVal>) -> Vec<String> {
    match bi_sprintf(&args.into_iter().map(evarg).collect::<Vec<_>>()).unwrap() {
        RVal::Character(v, _) => v.iter().map(|s| s.as_deref().unwrap_or("<NA>").to_string()).collect(),
        _ => panic!("sprintf must return character"),
    }
}

/// sprintf's contract, independent of any other program's output (the
/// comparison with R is tests/differential/cases/formatting.R): one
/// result per element of the longest argument, recycling, zero length,
/// NA formats, and the argument errors.
#[test]
fn sprintf_vectorises_recycles_and_rejects() {
    assert_eq!(sp(vec![ch("%g"), num(&[1.0, 2.0, 3.0])]).len(), 3, "one result per element");
    assert_eq!(sp(vec![chs(&["%g", "<%g>"]), num(&[1.0])]).len(), 2, "the format vector counts too");
    assert_eq!(sp(vec![ch("%s%g"), chs(&["a", "b"]), num(&[1.0, 2.0, 3.0, 4.0])]).len(), 4, "recycled to the longest");
    assert!(sp(vec![ch("%g"), num(&[])]).is_empty(), "a zero-length argument gives character(0)");
    let na_fmt = RVal::Character(vec![None].into(), Attrs::default());
    assert_eq!(sp(vec![na_fmt, num(&[1.0])]), ["<NA>"], "an NA format gives NA");
    assert!(bi_sprintf(&[evarg(ch("%d")), evarg(num(&[3.5]))]).is_err(), "%d of a fractional number");
    assert!(bi_sprintf(&[evarg(ch("%f")), evarg(ch("a"))]).is_err(), "%f of a string");
    assert!(bi_sprintf(&[evarg(ch("%d %d")), evarg(num(&[1.0]))]).is_err(), "too few arguments");
}

#[test]
fn toupper_basic() {
    let r = bi_toupper(&[evarg(ch("hello"))]).unwrap();
    match r { RVal::Character(v, _) => assert_eq!(v[0].as_deref(), Some("HELLO")), _ => panic!() }
}

#[test]
fn tolower_basic() {
    let r = bi_tolower(&[evarg(ch("HELLO"))]).unwrap();
    match r { RVal::Character(v, _) => assert_eq!(v[0].as_deref(), Some("hello")), _ => panic!() }
}

#[test]
fn substr_extracts_range() {
    // substr("abcdef", 2, 4) == "bcd"
    let r = bi_substr(&[
        evarg(ch("abcdef")),
        evarg(RVal::Integer(vec![Some(2)].into(), Attrs::default())),
        evarg(RVal::Integer(vec![Some(4)].into(), Attrs::default())),
    ]).unwrap();
    match r { RVal::Character(v, _) => assert_eq!(v[0].as_deref(), Some("bcd")), _ => panic!() }
}

#[test]
#[cfg(feature = "regex")]
fn grep_regex_anchors_match() {
    // `^foo` should match only strings beginning with "foo", not "barfoo".
    let r = bi_grep(&[evarg(ch("^foo")), evarg(chs(&["foobar", "barfoo", "foo"]))]).unwrap();
    match r {
        RVal::Integer(v, _) => {
            let got: Vec<i32> = v.iter().filter_map(|x| *x).collect();
            assert_eq!(got, vec![1, 3]);
        }
        _ => panic!(),
    }
}

#[cfg(feature = "regex")]
#[test]
fn gsub_regex_character_class() {
    // `[aeiou]` replaces all vowels with `_`.
    let r = bi_gsub(&[evarg(ch("[aeiou]")), evarg(ch("_")), evarg(ch("regular"))]).unwrap();
    match r {
        RVal::Character(v, _) => assert_eq!(v[0].as_deref(), Some("r_g_l_r")),
        _ => panic!(),
    }
}

#[cfg(feature = "regex")]
#[test]
fn fixed_arg_forces_literal_match() {
    // With fixed=TRUE, `.` matches a literal dot, not "any char".
    let r = bi_grep(&[
        evarg(ch(".")), evarg(chs(&["abc", "a.c", "xyz"])),
        EvalArg { name: Some(Arc::from("fixed")), value: RVal::Logical(vec![Some(true)].into(), Attrs::default()) },
    ]).unwrap();
    match r {
        RVal::Integer(v, _) => {
            let got: Vec<i32> = v.iter().filter_map(|x| *x).collect();
            assert_eq!(got, vec![2]);  // only "a.c" contains a literal dot
        }
        _ => panic!(),
    }
}

#[cfg(feature = "regex")]
#[test]
fn regexpr_returns_first_match_position() {
    // `\d+` finds "123" at 1-based position 5 in "abcd123ef".
    let r = bi_regexpr(&[evarg(ch(r"\d+")), evarg(ch("abcd123ef"))]).unwrap();
    match r {
        RVal::Integer(v, _) => assert_eq!(v[0], Some(5)),
        _ => panic!(),
    }
}

#[test]
fn grep_returns_matching_indices() {
    let r = bi_grep(&[evarg(ch("o")), evarg(chs(&["foo", "bar", "boop"]))]).unwrap();
    match r {
        RVal::Integer(v, _) => {
            let got: Vec<i32> = v.iter().filter_map(|x| *x).collect();
            assert_eq!(got, vec![1, 3]);
        }
        _ => panic!(),
    }
}

#[test]
fn grepl_returns_logical_vec() {
    let r = bi_grepl(&[evarg(ch("o")), evarg(chs(&["foo", "bar", "boop"]))]).unwrap();
    match r {
        RVal::Logical(v, _) => {
            let got: Vec<bool> = v.iter().filter_map(|x| *x).collect();
            assert_eq!(got, vec![true, false, true]);
        }
        _ => panic!(),
    }
}

#[test]
fn gsub_replaces_all() {
    let r = bi_gsub(&[evarg(ch("o")), evarg(ch("0")), evarg(ch("foobar"))]).unwrap();
    match r { RVal::Character(v, _) => assert_eq!(v[0].as_deref(), Some("f00bar")), _ => panic!() }
}

#[test]
fn sub_replaces_first() {
    let r = bi_sub(&[evarg(ch("o")), evarg(ch("0")), evarg(ch("foobar"))]).unwrap();
    match r { RVal::Character(v, _) => assert_eq!(v[0].as_deref(), Some("f0obar")), _ => panic!() }
}

#[test]
fn paste_joins_with_sep() {
    let r = bi_paste(&[
        evarg(ch("a")),
        evarg(ch("b")),
        evarg_named("sep", ch("-")),
    ]).unwrap();
    match r { RVal::Character(v, _) => assert_eq!(v[0].as_deref(), Some("a-b")), _ => panic!() }
}

#[test]
fn paste0_concatenates() {
    let r = bi_paste0(&[evarg(ch("a")), evarg(ch("b")), evarg(ch("c"))]).unwrap();
    match r { RVal::Character(v, _) => assert_eq!(v[0].as_deref(), Some("abc")), _ => panic!() }
}

#[test]
fn nchar_counts_bytes() {
    let r = bi_nchar(&[evarg(chs(&["abc", "12345"]))]).unwrap();
    match r {
        RVal::Integer(v, _) => {
            let got: Vec<i32> = v.iter().filter_map(|x| *x).collect();
            assert_eq!(got, vec![3, 5]);
        }
        _ => panic!(),
    }
}

#[test]
fn trimws_strips_whitespace() {
    let r = bi_trimws(&[evarg(ch("   hi  "))]).unwrap();
    match r { RVal::Character(v, _) => assert_eq!(v[0].as_deref(), Some("hi")), _ => panic!() }
}

#[test]
fn strsplit_splits_on_separator() {
    // R's strsplit returns a LIST (one character vector per input string).
    let r = bi_strsplit(&[evarg(ch("a,b,c")), evarg(ch(","))]).unwrap();
    match r {
        RVal::List(items, _) => match &items[0].1 {
            RVal::Character(v, _) => {
                let got: Vec<&str> = v.iter().filter_map(|x| x.as_deref()).collect();
                assert_eq!(got, vec!["a", "b", "c"]);
            }
            _ => panic!(),
        },
        _ => panic!(),
    }
}

#[test]
fn sprintf_substitutes_args() {
    let r = bi_sprintf(&[evarg(ch("hi %s, %d!")), evarg(ch("world")), evarg(RVal::Integer(vec![Some(7)].into(), Attrs::default()))]).unwrap();
    match r { RVal::Character(v, _) => assert_eq!(v[0].as_deref(), Some("hi world, 7!")), _ => panic!() }
}
