//! Out-of-distribution (OOD) test corpus.
//!
//! These sentences are drawn from domains that do NOT appear in the training
//! corpus (medical, legal, finance, architecture, music, space) — so no exact
//! match exists in the codebook. A semantic system's nearest-neighbor
//! reconstruction will be a topically-adjacent but non-exact sentence; the
//! test is whether the reconstruction retains meaning better than a bit-level
//! decode of a noise-corrupted baseline.
//!
//! This is the critical test that removes the "codebook ⊇ test set"
//! self-bias: the semantic scheme no longer has oracle access to the answer.

use crate::real_corpus::*;

fn combos<'a>(
    templates: &[&'a str],
    slots: &[(&'a str, &'a [&'a str])],
    out: &mut Vec<String>,
) {
    for tmpl in templates {
        expand(tmpl, slots, 0, tmpl.to_string(), out);
    }
}

fn expand(
    tmpl: &str,
    slots: &[(&str, &[&str])],
    i: usize,
    current: String,
    out: &mut Vec<String>,
) {
    if i == slots.len() {
        if !current.contains('{') {
            out.push(current);
        }
        return;
    }
    let (name, values) = slots[i];
    let needle = format!("{{{}}}", name);
    if current.contains(&needle) {
        for v in values {
            let next = current.replacen(&needle, v, 1);
            expand(tmpl, slots, i, next, out);
        }
    } else {
        expand(tmpl, slots, i + 1, current, out);
    }
}

pub fn build_ood_corpus() -> Vec<String> {
    let mut all = Vec::new();

    // --- Medical / health (OOD: not in training corpus) ---
    combos(
        &[
            "The patient reported {symptom} after taking the {medication} prescription.",
            "Her doctor ordered a {test} to rule out {condition}.",
            "The nurse administered {dose} of {medication} every {interval}.",
        ],
        &[
            ("symptom", &["dizziness", "nausea", "chest pain", "headaches", "fatigue"]),
            ("medication", &["antibiotic", "antihistamine", "antidepressant", "painkiller", "steroid"]),
            ("test", &["MRI", "blood test", "biopsy", "ECG", "ultrasound"]),
            ("condition", &["anemia", "hypertension", "diabetes", "arrhythmia", "pneumonia"]),
            ("dose", &["ten milligrams", "two pills", "a low dose", "the standard dose", "an injection"]),
            ("interval", &["four hours", "twelve hours", "morning", "evening", "eight hours"]),
        ],
        &mut all,
    );

    // --- Legal (OOD) ---
    combos(
        &[
            "The defendant filed a motion to dismiss the {case_type} lawsuit.",
            "Counsel cited precedent from a {year} {court} ruling on the matter.",
            "The judge ordered both parties to submit {document} within {interval}.",
        ],
        &[
            ("case_type", &["copyright", "antitrust", "defamation", "breach of contract", "class action"]),
            ("year", &["1996", "2004", "2011", "2018", "2022"]),
            ("court", &["Supreme Court", "appellate court", "district court", "state court", "federal court"]),
            ("document", &["briefs", "depositions", "exhibits", "affidavits", "motions"]),
            ("interval", &["thirty days", "two weeks", "a fortnight", "sixty days", "a month"]),
        ],
        &mut all,
    );

    // --- Finance / markets (OOD) ---
    combos(
        &[
            "Traders sold {amount} shares of the {sector} company after the earnings report.",
            "The central bank raised interest rates by {bps} basis points last {period}.",
            "Analysts downgraded the {sector} sector citing {reason}.",
        ],
        &[
            ("amount", &["ten thousand", "a million", "three million", "half a million", "two billion"]),
            ("sector", &["technology", "pharmaceutical", "energy", "banking", "automotive"]),
            ("bps", &["twenty five", "fifty", "seventy five", "one hundred", "ten"]),
            ("period", &["Tuesday", "quarter", "month", "meeting", "week"]),
            ("reason", &["inflation risk", "weak demand", "supply constraints", "regulatory concerns", "currency exposure"]),
        ],
        &mut all,
    );

    // --- Space / cosmology (OOD) ---
    combos(
        &[
            "Astronomers detected a {object} {verb_detect} in the {constellation} constellation.",
            "The spacecraft entered orbit around {body} and transmitted {data_type} to Earth.",
        ],
        &[
            ("object", &["pulsar", "black hole", "exoplanet", "supernova remnant", "quasar"]),
            ("verb_detect", &["rotating", "colliding", "emitting X-rays", "accelerating", "drifting"]),
            ("constellation", &["Orion", "Cygnus", "Lyra", "Cassiopeia", "Andromeda"]),
            ("body", &["Mars", "Europa", "Titan", "Ceres", "Enceladus"]),
            ("data_type", &["images", "spectra", "telemetry", "radar maps", "magnetometer readings"]),
        ],
        &mut all,
    );

    // --- Music / arts (OOD) ---
    combos(
        &[
            "The orchestra performed a {composer} symphony at the {venue} last night.",
            "The curator arranged a retrospective of the artist's {period} paintings.",
        ],
        &[
            ("composer", &["Mahler", "Brahms", "Shostakovich", "Sibelius", "Stravinsky"]),
            ("venue", &["concert hall", "opera house", "cathedral", "amphitheater", "conservatory"]),
            ("period", &["early", "late", "middle", "mature", "experimental"]),
        ],
        &mut all,
    );

    // --- Architecture / construction (OOD) ---
    combos(
        &[
            "The architect unveiled plans for a {count} floor {building} in the city center.",
            "Engineers reinforced the {structure} after inspectors found {issue}.",
        ],
        &[
            ("count", &["forty", "ten", "sixty", "twenty", "fifteen"]),
            ("building", &["tower", "museum", "library", "headquarters", "residential complex"]),
            ("structure", &["foundation", "support columns", "facade", "roof truss", "basement walls"]),
            ("issue", &["cracks", "corrosion", "water damage", "settling", "material fatigue"]),
        ],
        &mut all,
    );

    let mut seen = std::collections::HashSet::new();
    all.retain(|s| seen.insert(s.clone()));
    all
}

/// Paraphrase generator: produces a surface-form variant of an in-corpus
/// sentence that should still be semantically close. Used to test whether
/// the semantic system's reconstruction is robust to paraphrasing when the
/// paraphrased message is the one transmitted.
pub fn paraphrase(s: &str) -> String {
    // Light, deterministic lexical substitution. Not exhaustive — the point
    // is to perturb surface form while preserving meaning.
    let swaps: &[(&str, &str)] = &[
        (" last ", " this past "),
        (" the ", " this "),
        (" She ", " The woman "),
        (" He ", " The man "),
        (" ran ", " sprinted "),
        (" jumped ", " leapt "),
        (" walked ", " strolled "),
        (" flew ", " soared "),
        (" saw ", " spotted "),
        (" heard ", " listened to "),
        (" beautiful ", " lovely "),
        (" rain ", " downpour "),
        (" big ", " large "),
        (" small ", " tiny "),
    ];
    let mut t = format!(" {s} ");
    for (from, to) in swaps {
        t = t.replace(from, to);
    }
    t.trim().to_string()
}

/// Avoid warnings while exposing helpers downstream may want.
#[allow(dead_code)]
pub fn _keep_linked(_: &dyn Fn()) {
    let _ = build_corpus;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ood_corpus_is_distinct_from_training() {
        let ood = build_ood_corpus();
        let train = crate::real_corpus::build_corpus();
        let train_set: std::collections::HashSet<_> = train.into_iter().collect();
        let overlap = ood.iter().filter(|s| train_set.contains(*s)).count();
        assert_eq!(overlap, 0, "OOD corpus contaminated with {overlap} training sentences");
        assert!(ood.len() > 400, "OOD too small: {}", ood.len());
        eprintln!("OOD corpus: {} sentences", ood.len());
    }

    #[test]
    fn paraphrase_changes_surface_but_is_not_identity_for_templates_with_swap() {
        let original = "She ran to the lake last Friday";
        let p = paraphrase(original);
        assert_ne!(original, p, "paraphrase was a no-op: {p}");
    }
}
