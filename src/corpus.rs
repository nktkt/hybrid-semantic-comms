//! Sentence corpus with structured semantic variation.
//!
//! The grammar produces sentences from small, overlapping vocabulary so that
//! TF-IDF + SVD (LSA) recovers topical structure: animals cluster with motion,
//! humans cluster with communication, etc. This gives the semantic encoder
//! something non-trivial to learn.

pub fn build_corpus() -> Vec<String> {
    let animals = ["cat", "dog", "bird", "fish", "horse", "rabbit"];
    let humans = ["child", "woman", "man", "farmer", "teacher", "wizard"];
    let motions = ["ran", "jumped", "walked", "climbed", "swam", "flew"];
    let perceptions = ["saw", "heard", "watched", "noticed", "observed"];
    let comm_verbs = ["said", "whispered", "shouted", "asked", "told"];
    let places = ["garden", "forest", "lake", "meadow", "field", "river"];
    let phys_objects = ["ball", "stone", "tree", "fence", "house"];
    let abstr_objects = ["message", "dream", "story", "question", "answer"];

    let mut out = Vec::new();

    // Animals move through places.
    for a in animals {
        for m in motions {
            for p in places {
                out.push(format!("the {a} {m} to the {p}"));
            }
        }
    }

    // Animals perceive physical objects.
    for a in animals {
        for v in perceptions {
            for o in phys_objects {
                out.push(format!("the {a} {v} the {o}"));
            }
        }
    }

    // Humans communicate abstract content.
    for h in humans {
        for v in comm_verbs {
            for o in abstr_objects {
                out.push(format!("the {h} {v} a {o}"));
            }
        }
    }

    // Humans perceive animals.
    for h in humans {
        for v in perceptions {
            for a in animals {
                out.push(format!("the {h} {v} the {a}"));
            }
        }
    }

    // Humans move through places.
    for h in humans {
        for m in motions {
            for p in places {
                out.push(format!("the {h} {m} through the {p}"));
            }
        }
    }

    // Humans find physical objects.
    for h in humans {
        for o in phys_objects {
            for p in places {
                out.push(format!("the {h} found a {o} in the {p}"));
            }
        }
    }

    out
}

pub fn tokenize(s: &str) -> Vec<String> {
    s.split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase())
        .filter(|w| !w.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corpus_is_nonempty_and_unique_enough() {
        let c = build_corpus();
        assert!(c.len() > 500, "corpus too small: {}", c.len());
        let mut dedup = c.clone();
        dedup.sort();
        dedup.dedup();
        assert_eq!(dedup.len(), c.len(), "corpus has duplicates");
    }

    #[test]
    fn tokenizer_handles_basic() {
        let t = tokenize("The Cat ran.");
        assert_eq!(t, vec!["the", "cat", "ran"]);
    }
}
