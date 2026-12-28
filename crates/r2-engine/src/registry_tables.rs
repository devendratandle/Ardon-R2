//! Single source of truth for the built-in package registration tables.
//!
//! These tables used to be duplicated verbatim: once in `Engine::new()`
//! (startup registration) and once in `try_reload_base()` (re-registering
//! a `base`/`stats`/`graphics`/`utils` layer after `detach()` +
//! `library()`). The two copies had already drifted — the reload copy of
//! `base` was missing ~16 functions (`log2`/`log10`/`log1p`/`expm1`, all
//! the trig functions, `sign`/`trunc`) — so a detach+reload silently
//! dropped them.
//!
//! Both call sites now read from the functions here, so:
//!   * a new built-in is registered in **one** place, and
//!   * startup and reload can never diverge again.
//!
//! `use super::*` pulls the `bi_*` functions (private to the crate root)
//! into scope — a child module may name its parent's private items.

use super::*;

/// CORE tier — immutable, cannot be masked or detached. Not reloadable,
/// so this one is only used by `Engine::new()`.
pub(crate) fn core_table() -> Vec<(&'static str, BuiltinFn)> {
    vec![
        ("c",bi_c),("length",bi_length),("print",bi_print),("cat",bi_cat),
        ("View",bi_view),("clear",bi_clear),("cls",bi_clear),("clr",bi_clear),
        ("typeof",bi_typeof),("class",bi_class),("is.na",bi_is_na),
        ("is.nan",bi_is_nan),("is.infinite",bi_is_infinite),("is.finite",bi_is_finite),
        ("is.numeric",bi_is_num),("is.character",bi_is_chr),("is.logical",bi_is_lgl),
        ("as.numeric",bi_as_num),("as.single",bi_as_single),("is.single",bi_is_single),
        ("as.character",bi_as_chr),("as.integer",bi_as_int),
        ("as.factor",bi_as_factor),("as.logical",bi_as_logical),("as.data.frame",bi_as_data_frame),
        ("is.data.frame",bi_is_data_frame),("is.factor",bi_is_factor),("is.ordered",bi_is_ordered),("is.matrix",bi_is_matrix),
        ("list",bi_list),("list.meta",bi_list_meta),
        ("data.frame",bi_df),("matrix",bi_matrix),("tensor",bi_tensor),
        ("strict",bi_strict),("lenient",bi_lenient),
        // library/detach/require are CORE — no addon can override them
        ("library",bi_library),("detach",bi_detach),("require",bi_require),
        ("installed.packages",bi_installed_packages),(".libPaths",bi_lib_paths),
        ("install.from.dir",bi_install_from_dir),("install.from.zip",bi_install_from_zip),
        ("install.from.github",bi_install_from_github),("uninstall",bi_uninstall),
        ("install.packages",bi_install_packages),
    ]
}

/// BASE tier — can be masked by addons, can be detached + reloaded.
pub(crate) fn base_table() -> Vec<(&'static str, BuiltinFn)> {
    vec![
        ("seq",bi_seq),("rep",bi_rep),("paste",bi_paste),("paste0",bi_paste0),
        ("which",bi_which),("sort",bi_sort),("rev",bi_rev),("unique",bi_unique),
        ("seq_len",bi_seq_len),("seq_along",bi_seq_along),("unlist",bi_unlist),("setNames",bi_set_names),("unname",bi_unname),("append",bi_append),("pmin",bi_pmin),("pmax",bi_pmax),("setdiff",bi_setdiff),("union",bi_union),("intersect",bi_intersect),("invisible",bi_invisible),("(",bi_paren),("inherits",bi_inherits),("cut",bi_cut),("signif",bi_signif),("Reduce",bi_reduce),("Filter",bi_filter_fp),("Map",bi_map),("split",bi_split),("stopifnot",bi_stopifnot),("outer",bi_outer),("attr",bi_attr),("attributes",bi_attributes),("structure",bi_structure),("format",bi_format),("%in%",bi_in),("match",bi_match),("factorial",bi_factorial),("choose",bi_choose),("gamma",bi_gamma),("lgamma",bi_lgamma),("beta",bi_beta),("combn",bi_combn),("mad",bi_mad),("fivenum",bi_fivenum),("numeric",bi_numeric),("integer",bi_integer),("character",bi_character),("logical",bi_logical),("as.matrix",bi_as_matrix),("as.vector",bi_as_vector),("as.list",bi_as_list),("is.function",bi_is_function),("is.list",bi_is_list),("is.vector",bi_is_vector),("is.element",bi_in),("substring",bi_substring),("readLines",bi_read_lines),("writeLines",bi_write_lines),("uniroot",bi_uniroot),("integrate",bi_integrate),("optimize",bi_optimize),("optim",bi_optim),("optimHess",bi_optim_hess),("nlm",bi_nlm),("nlminb",bi_nlminb),("Find",bi_find),("Position",bi_position),("rapply",bi_rapply),("Vectorize",bi_vectorize),(".vectorize_call",bi_vectorize_call),("sweep",bi_sweep),("array",bi_array),("lengths",bi_lengths),("match.arg",bi_match_arg),("ave",bi_ave),("nargs",bi_nargs),
        // Phase L.1 — first-class language objects (quote is an NSE special
        // form in eval_in, not registered here).
        ("eval",bi_eval),("parse",bi_parse),("deparse",bi_deparse),("as.formula",bi_as_formula),("formula",bi_as_formula),("reformulate",bi_reformulate),("call",bi_call),("as.call",bi_as_call),
        // Phase L.2 — function introspection (read-only).
        ("body",bi_body),("formals",bi_formals),("args",bi_args),
        // Common base predicates/comparison.
        ("isTRUE",bi_is_true),("isFALSE",bi_is_false),("identical",bi_identical),("all.equal",bi_all_equal),("diag",bi_diag),("toString",bi_to_string),
        // Replacement functions: `names(x)<-`, `colnames(x)<-`, `rownames(x)<-`.
        ("names<-",bi_names_set),("attr<-",bi_attr_set),("class<-",bi_class_set),("colnames<-",bi_colnames_set),("rownames<-",bi_rownames_set),("diag<-",bi_diag_set),("noquote",bi_noquote),("anyNA",bi_any_na),("dim<-",bi_dim_set),("dimnames<-",bi_dimnames_set),
        ("gregexpr",bi_gregexpr),("regmatches",bi_regmatches),
        // Operators as functions (for Reduce/Map/do.call).
        ("+",bi_op_add),("-",bi_op_sub),("*",bi_op_mul),("/",bi_op_div),("^",bi_op_pow),("%%",bi_op_mod),
        ("==",bi_op_eq),("!=",bi_op_ne),("<",bi_op_lt),(">",bi_op_gt),("<=",bi_op_le),(">=",bi_op_ge),
        // Phase L.3 — NSE call introspection (substitute/bquote are NSE
        // special forms in eval_in, not registered here).
        ("match.call",bi_match_call),("sys.call",bi_sys_call),
        ("abs",bi_abs),("sqrt",bi_sqrt),("round",bi_round),("max",bi_max),("min",bi_min),
        ("nchar",bi_nchar),("toupper",bi_toupper),("tolower",bi_tolower),
        ("substr",bi_substr),("grep",bi_grep),("gsub",bi_gsub),("strsplit",bi_strsplit),
        ("sub",bi_sub),("grepl",bi_grepl),("regexpr",bi_regexpr),
        ("duplicated",bi_duplicated),("order",bi_order),("rank",bi_rank),
        ("cummax",bi_cummax),("cummin",bi_cummin),
        ("filter",bi_filter),("select",bi_select),("arrange",bi_arrange),("mutate",bi_mutate),
        ("factor",bi_factor),("names",bi_names),("nrow",bi_nrow),("ncol",bi_ncol),
        ("table",bi_table),("sapply",bi_sapply),("lapply",bi_lapply),("mapply",bi_mapply),("vapply",bi_vapply),("mclapply",bi_mclapply),("par.lapply",bi_mclapply),("par.sapply",bi_par_sapply),("explain",bi_explain),
        // data manipulation
        ("rbind",bi_rbind),("cbind",bi_cbind),("merge",bi_merge),
        // NA handling
        ("na.omit",bi_na_omit),("complete.cases",bi_complete_cases),
        ("is.null",bi_is_null),("ifelse",bi_ifelse),
        // apply family
        ("apply",bi_apply),("tapply",bi_tapply),("aggregate",bi_aggregate),("by",bi_by),("rowsum",bi_rowsum),
        ("do.call",bi_do_call),
        // math
        ("log",bi_log),("exp",bi_exp),("ceiling",bi_ceiling),("floor",bi_floor),
        ("log2",bi_log2),("log10",bi_log10),("log1p",bi_log1p),("expm1",bi_expm1),
        ("asinh",bi_asinh),("acosh",bi_acosh),("atanh",bi_atanh),
        ("cospi",bi_cospi),("sinpi",bi_sinpi),("tanpi",bi_tanpi),
        ("digamma",bi_digamma),("trigamma",bi_trigamma),
        ("lbeta",bi_lbeta),("lchoose",bi_lchoose),("lfactorial",bi_lfactorial),
        ("get",bi_get),("assign",bi_assign),("conditionMessage",bi_condition_message),
        // trigonometry (Phase R.M.1)
        ("sin",bi_sin),("cos",bi_cos),("tan",bi_tan),
        ("asin",bi_asin),("acos",bi_acos),("atan",bi_atan),("atan2",bi_atan2),
        ("sinh",bi_sinh),("cosh",bi_cosh),("tanh",bi_tanh),
        ("sign",bi_sign),("trunc",bi_trunc),
        ("cumsum",bi_cumsum),("cumprod",bi_cumprod),("diff",bi_diff),
        // rolling-window (Phase K.9)
        ("rollsum",bi_rollsum),("rollmean",bi_rollmean),("rollmax",bi_rollmax),("rollmin",bi_rollmin),("rollsd",bi_rollsd),
        // more base
        ("which.min",bi_which_min),("which.max",bi_which_max),("range",bi_range),
        ("prod",bi_prod),("any",bi_any),("all",bi_all),
        ("trimws",bi_trimws),("startsWith",bi_starts_with),("endsWith",bi_ends_with),
        ("sprintf",bi_sprintf),("stop",bi_stop),("conditionCall",bi_condition_call),("warning",bi_warning),("message",bi_message),
        ("ls",bi_ls),("rm",bi_rm),("exists",bi_exists),
        // factor and data inspection
        ("levels",bi_levels),("nlevels",bi_nlevels),
        ("contr.treatment",bi_contr_treatment),("contr.sum",bi_contr_sum),("contr.helmert",bi_contr_helmert),("contr.poly",bi_contr_poly),("contr.SAS",bi_contr_sas),
        ("contrasts",bi_contrasts),("contrasts<-",bi_contrasts_set),("C",bi_c_contrasts),("relevel",bi_relevel),("options",bi_options),
        ("model.matrix",bi_model_matrix),("contrast",bi_contrast),("summary.lm",bi_summary_lm),
        ("dim",bi_dim),("colnames",bi_colnames),("rownames",bi_rownames),
        ("data",bi_data),
        // row/col operations
        ("rowSums",bi_rowSums),("colSums",bi_colSums),("rowMeans",bi_rowMeans),("colMeans",bi_colMeans),
        ("set.seed",bi_set_seed),("Sys.sleep",bi_Sys_sleep),("readline",bi_readline),
        ("as.Date",bi_as_date),("as.POSIXct",bi_as_posixct),("format.Date",bi_format_time),
        ("format.POSIXct",bi_format_time),("strftime",bi_format_time),("Sys.Date",bi_sys_date),("Sys.time",bi_sys_time),
        ("difftime",bi_difftime),
        ("ts",bi_ts),("tsp",bi_tsp),("start",bi_ts_start),("end",bi_ts_end),
        ("frequency",bi_frequency),("deltat",bi_deltat),("time",bi_time_idx),
        ("cycle",bi_cycle),("window",bi_window),("is.ts",bi_is_ts),
        ("xts",bi_xts),("index",bi_index),("coredata",bi_coredata),("is.xts",bi_is_xts),
        ("xts.subset",bi_xts_subset),("first",bi_first),("last",bi_last),
        ("na.locf",bi_na_locf),("merge.xts",bi_merge_xts),
        ("acf",bi_acf),("pacf",bi_pacf),("decompose",bi_decompose),
        ("is.regular",bi_is_regular),("periodicity",bi_periodicity),
        ("lag",bi_lag),("diff_ts",bi_diff_ts),
        ("to.daily",bi_to_daily),("to.weekly",bi_to_weekly),
        ("to.monthly",bi_to_monthly),("to.quarterly",bi_to_quarterly),
        ("to.yearly",bi_to_yearly),
        ("apply.daily",bi_apply_daily),("apply.weekly",bi_apply_weekly),
        ("apply.monthly",bi_apply_monthly),("apply.quarterly",bi_apply_quarterly),
        ("apply.yearly",bi_apply_yearly),
        ("tithi",bi_tithi),("hindu.date",bi_hindu_date),("hnc.date",bi_hnc_date),
    ]
}

/// STATS tier — distributions, models, ML, linear algebra.
pub(crate) fn stats_table() -> Vec<(&'static str, BuiltinFn)> {
    vec![
        ("sum",bi_sum),("mean",bi_mean),("sd",bi_sd),("var",bi_var),("cor",bi_cor),("cov",bi_cov),
        ("lm",bi_lm),("summary",bi_summary),("plssem",bi_plssem),("csem",bi_plssem),
        ("rnorm",bi_rnorm),("dnorm",bi_dnorm),("runif",bi_runif),("sample",bi_sample),
        ("dexp",bi_dexp),("pexp",bi_pexp),("qexp",bi_qexp),("dbinom",bi_dbinom),("pbinom",bi_pbinom),("dpois",bi_dpois),("ppois",bi_ppois),("dt",bi_dt),("pt",bi_pt),("dchisq",bi_dchisq),("pchisq",bi_pchisq),("pf",bi_pf),("rexp",bi_rexp),("dgamma",bi_dgamma),("pgamma",bi_pgamma),("qgamma",bi_qgamma),("rgamma",bi_rgamma),("dbeta",bi_dbeta),("pbeta",bi_pbeta),("qbeta",bi_qbeta),("rbeta",bi_rbeta),("df",bi_df_density),("rchisq",bi_rchisq),("rt",bi_rt),("dunif",bi_dunif),("punif",bi_punif),("qunif",bi_qunif),("dweibull",bi_dweibull),("pweibull",bi_pweibull),("qweibull",bi_qweibull),("rweibull",bi_rweibull),("dlnorm",bi_dlnorm),("plnorm",bi_plnorm),("qlnorm",bi_qlnorm),("rlnorm",bi_rlnorm),("dcauchy",bi_dcauchy),("pcauchy",bi_pcauchy),("qcauchy",bi_qcauchy),("rcauchy",bi_rcauchy),("dlogis",bi_dlogis),("plogis",bi_plogis),("qlogis",bi_qlogis),("rlogis",bi_rlogis),("dgeom",bi_dgeom),("pgeom",bi_pgeom),("qgeom",bi_qgeom),("rgeom",bi_rgeom),("dnbinom",bi_dnbinom),("pnbinom",bi_pnbinom),("qnbinom",bi_qnbinom),("rnbinom",bi_rnbinom),("dhyper",bi_dhyper),("phyper",bi_phyper),("qhyper",bi_qhyper),("rhyper",bi_rhyper),("qt",bi_qt),("qchisq",bi_qchisq),("qf",bi_qf),("qbinom",bi_qbinom),("qpois",bi_qpois),("density",bi_density),
        // more distributions
        ("pnorm",bi_pnorm),("qnorm",bi_qnorm),("rbinom",bi_rbinom),("rpois",bi_rpois),
        // more stats
        ("median",bi_median),("quantile",bi_quantile),
        // hypothesis tests
        ("t.test",bi_t_test),("chisq.test",bi_chisq_test),("hotelling.test",bi_hotelling_test),("manova",bi_manova),("lmer",bi_lmer),
        // model accessors
        ("predict",bi_predict),("residuals",bi_residuals),("fitted",bi_fitted),("coef",bi_coef),("deviance",bi_deviance),("logLik",bi_loglik),("AIC",bi_aic),("BIC",bi_bic),("nobs",bi_nobs),
        ("glm",bi_glm),("confint",bi_confint),("binomial",bi_binomial),("gaussian",bi_gaussian),("poisson",bi_poisson),("subset",bi_subset),("transform",bi_transform),
        // ML functions
        ("dimnames",bi_dimnames),("I",bi_asis),("as.difftime",bi_as_difftime),("weekdays",bi_weekdays),("months",bi_months),("oldClass",bi_old_class),("unclass",bi_unclass),("is.integer",bi_is_integer),("row",bi_row),("col",bi_col),
        ("qr",bi_qr),("is.qr",bi_is_qr),("qr.Q",bi_qr_q),("qr.R",bi_qr_r),("qr.X",bi_qr_x),("qr.coef",bi_qr_coef),("qr.qy",bi_qr_qy),("qr.qty",bi_qr_qty),("qr.resid",bi_qr_resid),("qr.fitted",bi_qr_fitted),("qr.solve",bi_qr_solve),
        ("svd",bi_svd),("chol",bi_chol),("eigen",bi_eigen),("prcomp",bi_prcomp),("solve",bi_solve),("det",bi_det),("backsolve",bi_backsolve),("forwardsolve",bi_forwardsolve),("rcond",bi_rcond),("kappa",bi_kappa),("mmap.write",bi_mmap_write),("mmap.col",bi_mmap_col),("mmap.map",bi_mmap_map),("mmap.csv",bi_mmap_csv),("mmap.lm",bi_mmap_lm),("read.parquet",bi_read_parquet),("mem.budget",bi_mem_budget),("mem.status",bi_mem_status),("mem.spill",bi_mem_spill),("mem.restore",bi_mem_restore),("gpu.enable",bi_gpu_enable),("gpu.status",bi_gpu_status),("gpu.map",bi_gpu_map),
        ("llm.new",bi_llm_new),("llm.train",bi_llm_train),("llm.generate",bi_llm_generate),("llm.save",bi_llm_save),("llm.load",bi_llm_load),("llm.resume",bi_llm_resume),("llm.finetune",bi_llm_finetune),("llm.freeze",bi_llm_freeze),("llm.lora",bi_llm_lora),("llm.save.adapter",bi_llm_save_adapter),("llm.load.adapter",bi_llm_load_adapter),("llm.info",bi_llm_info),("llm.inspect",bi_llm_inspect),("llm.free",bi_llm_free),
        ("kmeans",bi_kmeans),("knn",bi_knn),("naive.bayes",bi_naive_bayes),("scale",bi_scale),
        ("rpart",bi_rpart),("rpart.control",bi_rpart_control),("randomForest",bi_random_forest),("importance",bi_importance),("nnet",bi_nnet),("svm",bi_svm),("apriori",bi_apriori),("inspect",bi_inspect),("rf",bi_rf),("gbm",bi_gbm),("cv",bi_cv),("aov",bi_aov),("anova",bi_anova),("cor.test",bi_cor_test),("shapiro.test",bi_shapiro_test),("wilcox.test",bi_wilcox_test),("fisher.test",bi_fisher_test),
        ("ansari.test",bi_ansari_test),("bartlett.test",bi_bartlett_test),("binom.test",bi_binom_test),("Box.test",bi_box_test),("fligner.test",bi_fligner_test),("friedman.test",bi_friedman_test),
        ("kruskal.test",bi_kruskal_test),("ks.test",bi_ks_test),("mantelhaen.test",bi_mantelhaen_test),("mcnemar.test",bi_mcnemar_test),("mood.test",bi_mood_test),("oneway.test",bi_oneway_test),
        ("p.adjust",bi_p_adjust),("pairwise.prop.test",bi_pairwise_prop_test),("pairwise.t.test",bi_pairwise_t_test),("pairwise.wilcox.test",bi_pairwise_wilcox_test),("poisson.test",bi_poisson_test),
        ("power.anova.test",bi_power_anova_test),("power.prop.test",bi_power_prop_test),("power.t.test",bi_power_t_test),("PP.test",bi_pp_test),("prop.test",bi_prop_test),
        ("prop.trend.test",bi_prop_trend_test),("quade.test",bi_quade_test),("var.test",bi_var_test),("weighted.mean",bi_weighted_mean),("IQR",bi_iqr),("confusion.matrix",bi_confusion_matrix),
        ("TukeyHSD",bi_tukey_hsd),("PostHocTest",bi_post_hoc_test),("ScheffeTest",bi_scheffe_test),("DunnettTest",bi_dunnett_test),("DunnTest",bi_dunn_test),("GamesHowellTest",bi_games_howell_test),
        ("dist",bi_dist),("as.dist",bi_as_dist),("hclust",bi_hclust),("cutree",bi_cutree),("cophenetic",bi_cophenetic),("rect.hclust",bi_rect_hclust),
        ("roc",bi_roc),("auc",bi_auc),("ci.auc",bi_ci_auc),("coords",bi_coords),("roc.test",bi_roc_test),
        ("cld",bi_cld),("ptukey",bi_ptukey),("qtukey",bi_qtukey),
    ]
}

/// GRAPHICS tier — high-level plots, overlays, devices, color helpers.
pub(crate) fn graphics_table() -> Vec<(&'static str, BuiltinFn)> {
    vec![
        ("plot",bi_plot),("hist",bi_hist),("pretty",bi_pretty),("nclass.Sturges",bi_nclass_sturges),("boxplot",bi_boxplot),("barplot",bi_barplot),("pairs",bi_pairs),("pie",bi_pie),("matplot",bi_matplot),("plot.new",bi_plot_new),("plot.window",bi_plot_window),
        ("save.plot",bi_save_plot),
        ("lines",bi_lines),("points",bi_points),("abline",bi_abline),("legend",bi_legend),("text",bi_text),("title",bi_title),("axis",bi_axis),("rect",bi_rect),
        ("par",bi_par),("dev.off",bi_dev_off),("save_plot",bi_save_plot),("dev.view",bi_dev_view),("pdf",bi_pdf),("png",bi_png),("svg",bi_svg),
        // Session B — multi-device graphics. Each `dev.new()` opens a
        // fresh plot window; `dev.set()` / `dev.list()` / `dev.cur()`
        // navigate the open devices.
        ("dev.new",bi_dev_new),("dev.set",bi_dev_set),("dev.list",bi_dev_list),
        ("dev.cur",bi_dev_cur),
        // R-style color helpers — pure functions, available to
        // any plot call's col= / border= argument.
        ("rgb",bi_rgb),("gray",bi_gray),("grey",bi_gray),("hsv",bi_hsv),
        ("rainbow",bi_rainbow),("heat.colors",bi_heat_colors),
        ("terrain.colors",bi_terrain_colors),("topo.colors",bi_topo_colors),
        ("cm.colors",bi_cm_colors),("adjustcolor",bi_adjustcolor),
    ]
}

/// UTILS tier — I/O, inspection, session helpers.
pub(crate) fn utils_table() -> Vec<(&'static str, BuiltinFn)> {
    vec![
        ("head",bi_head),("tail",bi_tail),("str",bi_str),
        ("read.csv",bi_read_csv_v2),("write.csv",bi_write_csv),("make.names",bi_make_names),
        ("search",bi_search),("t",bi_transpose),("crossprod",bi_crossprod),
        ("source",bi_source),("force",bi_paren),("proc.time",crate::special_forms::bi_proc_time),("system.time",bi_system_time),
        ("read.table",bi_read_table),("write.table",bi_write_table),("read.delim",bi_read_delim),
        ("help",bi_help),("getwd",bi_getwd),("setwd",bi_setwd),
        ("tempfile",bi_tempfile),("tempdir",bi_tempdir),("file.exists",bi_file_exists),("list.files",bi_list_files),("dir",bi_list_files),("file.path",bi_file_path),("basename",bi_basename),("dirname",bi_dirname),("Sys.getenv",bi_sys_getenv),("save",bi_save),("load",bi_load),("version",bi_version),(".Internal",bi_internal),
    ]
}

/// A builtin by name from any of the tables, attached or not.
pub(crate) fn builtin(name: &str) -> Option<BuiltinFn> {
    [core_table(), base_table(), stats_table(), graphics_table(), utils_table()].iter()
        .flatten().find(|(n, _)| *n == name).map(|(_, f)| *f)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A name registered in two layers is resolved from the LAST-loaded
    /// one (`Registry::resolve` searches non-core layers in reverse), so a
    /// duplicate does not merely waste a slot — it silently replaces the
    /// intended implementation. `Sys.time` was registered in `base` as
    /// POSIXct and again in `utils` as a bare number; the `utils` copy won
    /// and `class(Sys.time())` came out `"numeric"`. This keeps every name
    /// unique across all five tables.
    #[test]
    fn no_builtin_is_registered_twice() {
        let tables: [(&str, Vec<(&'static str, BuiltinFn)>); 5] = [
            ("core", core_table()),
            ("base", base_table()),
            ("stats", stats_table()),
            ("graphics", graphics_table()),
            ("utils", utils_table()),
        ];
        let mut seen: std::collections::HashMap<&str, &str> = Default::default();
        let mut dups = Vec::new();
        for (layer, table) in &tables {
            for (name, _) in table {
                if let Some(prev) = seen.insert(name, layer) {
                    dups.push(format!("{name} ({prev} and {layer})"));
                }
            }
        }
        assert!(dups.is_empty(), "duplicate registrations: {}", dups.join(", "));
    }
}
