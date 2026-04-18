//! Realistic multi-domain English corpus.
//!
//! Unlike the toy 6-animal grammar, this generator produces sentences across
//! ~10 topics (weather, travel, cooking, work, nature, sports, tech, emotion,
//! science, dialogue) with rich within-topic vocabulary. This gives the BERT
//! encoder real semantic structure to exploit and the codebook genuine
//! topical diversity.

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

pub fn build_corpus() -> Vec<String> {
    let mut all: Vec<String> = Vec::new();

    // --- Weather ---
    combos(
        &[
            "It {intensity} {phenomenon} all {timewindow} in the {region}.",
            "The {phenomenon} {verb_past} the {landmark} {timewindow}.",
            "Forecasters predict {phenomenon} across the {region} tomorrow.",
            "A {adj_weather} front moved through the {region} overnight.",
        ],
        &[
            ("intensity", &["gently", "heavily", "steadily", "briefly", "fiercely"]),
            ("phenomenon", &["rained", "snowed", "hailed", "drizzled", "stormed"]),
            ("timewindow", &["morning", "afternoon", "evening", "night", "weekend"]),
            ("region", &["valley", "coastline", "mountains", "plains", "suburbs"]),
            ("verb_past", &["flooded", "battered", "cooled", "reached", "passed"]),
            ("landmark", &["harbor", "bridge", "airport", "city center", "farmlands"]),
            ("adj_weather", &["cold", "warm", "humid", "dry", "tropical"]),
        ],
        &mut all,
    );

    // --- Travel ---
    combos(
        &[
            "We took the {transport} from {city_a} to {city_b} last {day}.",
            "The {transport} to {city_b} was delayed by {reason}.",
            "Her flight landed in {city_b} after a {duration} journey.",
            "Travelers complained about the {problem} at {city_a} station.",
        ],
        &[
            ("transport", &["train", "bus", "ferry", "plane", "coach"]),
            ("city_a", &["Paris", "Tokyo", "Berlin", "Madrid", "Seoul"]),
            ("city_b", &["London", "Rome", "Osaka", "Lisbon", "Sydney"]),
            ("day", &["Monday", "Friday", "weekend", "month", "summer"]),
            ("reason", &["a storm", "a strike", "an engine fault", "heavy traffic", "fog"]),
            ("duration", &["long", "six hour", "ten hour", "brief", "tiring"]),
            ("problem", &["crowds", "delays", "noise", "prices", "heat"]),
        ],
        &mut all,
    );

    // --- Cooking ---
    combos(
        &[
            "She {cook_verb} the {ingredient} with {spice} for {time}.",
            "The recipe calls for {amount} of {ingredient} and fresh {spice}.",
            "He served the {dish} with {side} and a glass of {drink}.",
        ],
        &[
            ("cook_verb", &["roasted", "simmered", "grilled", "fried", "steamed"]),
            ("ingredient", &["chicken", "salmon", "tofu", "mushrooms", "lamb"]),
            ("spice", &["garlic", "rosemary", "paprika", "ginger", "thyme"]),
            ("time", &["twenty minutes", "an hour", "three minutes", "half an hour", "two hours"]),
            ("amount", &["two cups", "a handful", "three spoons", "a pinch", "half a pound"]),
            ("dish", &["curry", "risotto", "stew", "pasta", "soup"]),
            ("side", &["rice", "salad", "bread", "vegetables", "potatoes"]),
            ("drink", &["wine", "water", "tea", "juice", "beer"]),
        ],
        &mut all,
    );

    // --- Work / meetings ---
    combos(
        &[
            "The {team} team {action} the {artifact} before {deadline}.",
            "Our manager canceled the {meeting} scheduled for {day}.",
            "He submitted the {artifact} to {stakeholder} last {day}.",
        ],
        &[
            ("team", &["engineering", "marketing", "legal", "design", "finance"]),
            ("action", &["shipped", "reviewed", "approved", "rewrote", "delayed"]),
            ("artifact", &["proposal", "budget", "prototype", "report", "roadmap"]),
            ("deadline", &["the quarter end", "Friday", "the board meeting", "the launch", "review"]),
            ("meeting", &["standup", "planning session", "review", "retrospective", "workshop"]),
            ("day", &["Monday", "Wednesday", "week", "morning", "evening"]),
            ("stakeholder", &["the client", "the board", "the partner", "the investors", "the CTO"]),
        ],
        &mut all,
    );

    // --- Nature / wildlife ---
    combos(
        &[
            "A flock of {bird} flew over the {place} at {time}.",
            "The {animal} {verb} through the {place} in search of {target}.",
            "Ecologists observed {count} {animal} near the {place}.",
        ],
        &[
            ("bird", &["geese", "swallows", "pelicans", "cranes", "hawks"]),
            ("place", &["marsh", "canyon", "meadow", "estuary", "woodland"]),
            ("time", &["dawn", "dusk", "noon", "midnight", "sunrise"]),
            ("animal", &["wolf", "bear", "otter", "deer", "fox"]),
            ("verb", &["wandered", "hunted", "roamed", "drifted", "prowled"]),
            ("target", &["food", "shelter", "water", "mates", "prey"]),
            ("count", &["three", "a dozen", "several", "many", "dozens of"]),
        ],
        &mut all,
    );

    // --- Sports ---
    combos(
        &[
            "The {team} beat their rivals {score} in the {tourney} final.",
            "She broke the {event} record by {margin} at the {tourney}.",
            "His {injury} kept him out of the {event} for the rest of the season.",
        ],
        &[
            ("team", &["home team", "visitors", "defending champions", "underdogs", "hosts"]),
            ("score", &["three to one", "two nil", "ten to eight", "five to four", "seven to six"]),
            ("tourney", &["championship", "cup", "league", "tournament", "open"]),
            ("event", &["marathon", "sprint", "triathlon", "high jump", "freestyle"]),
            ("margin", &["two seconds", "a full meter", "a narrow gap", "half a second", "one lap"]),
            ("injury", &["knee injury", "shoulder strain", "ankle sprain", "wrist fracture", "back pain"]),
        ],
        &mut all,
    );

    // --- Tech / systems ---
    combos(
        &[
            "The {system} crashed after the {trigger} last {day}.",
            "Engineers deployed a patch that fixed the {bug} on {system}.",
            "The new {feature} reduced {metric} by {pct} in production.",
        ],
        &[
            ("system", &["database", "proxy", "scheduler", "cache", "gateway"]),
            ("trigger", &["upgrade", "config change", "load spike", "migration", "failover"]),
            ("day", &["night", "morning", "week", "release", "deploy"]),
            ("bug", &["memory leak", "race condition", "timeout", "crash", "data loss"]),
            ("feature", &["index", "cache layer", "scheduler", "autoscaler", "rate limiter"]),
            ("metric", &["latency", "error rate", "cost", "CPU use", "memory use"]),
            ("pct", &["twenty percent", "half", "a third", "forty percent", "ten percent"]),
        ],
        &mut all,
    );

    // --- Emotion / interpersonal ---
    combos(
        &[
            "She {emotion_v} at her {relation} after hearing the news.",
            "He could not hide his {emotion_n} when he saw the {object}.",
            "They shared a {emotion_adj} moment at the {place}.",
        ],
        &[
            ("emotion_v", &["smiled", "frowned", "laughed", "sighed", "stared"]),
            ("relation", &["mother", "brother", "colleague", "friend", "partner"]),
            ("emotion_n", &["joy", "surprise", "fear", "relief", "disappointment"]),
            ("object", &["letter", "photograph", "gift", "message", "result"]),
            ("emotion_adj", &["quiet", "tender", "awkward", "bittersweet", "joyful"]),
            ("place", &["station", "garden", "cafe", "beach", "doorstep"]),
        ],
        &mut all,
    );

    // --- Science ---
    combos(
        &[
            "The experiment showed that {particle} emit {emission} under {condition}.",
            "Researchers published a paper on {topic} in a leading journal.",
            "Her simulation predicted the {phenomenon} with high accuracy.",
        ],
        &[
            ("particle", &["electrons", "photons", "neutrinos", "muons", "positrons"]),
            ("emission", &["X-rays", "radio waves", "heat", "light", "gamma rays"]),
            ("condition", &["strong fields", "extreme pressure", "cold", "vacuum", "high current"]),
            ("topic", &["dark matter", "protein folding", "climate models", "quantum memory", "RNA editing"]),
            ("phenomenon", &["shockwave", "turbulence", "resonance", "bifurcation", "decay"]),
        ],
        &mut all,
    );

    // --- Dialogue / communication ---
    combos(
        &[
            "He asked whether the {topic} would be discussed at the {event}.",
            "She told her {relation} that the {plan} was postponed.",
            "The spokesperson denied rumors about the {topic} at a press conference.",
        ],
        &[
            ("topic", &["merger", "budget", "resignation", "lawsuit", "investigation"]),
            ("event", &["meeting", "hearing", "conference", "briefing", "review"]),
            ("relation", &["sister", "boss", "colleague", "neighbor", "parents"]),
            ("plan", &["trip", "wedding", "launch", "interview", "move"]),
        ],
        &mut all,
    );

    // Deduplicate while preserving order.
    let mut seen = std::collections::HashSet::new();
    all.retain(|s| seen.insert(s.clone()));
    all
}

/// Split the corpus into a (codebook, held_out) pair for non-memorization
/// testing. The held-out set is same-distribution (same templates, same
/// domains) but **disjoint** from the codebook: no sentence appears in both.
///
/// This lets Claim 1 and Claim 4 be re-asserted without the confound that
/// "test messages were in the training codebook." Passing those claims on
/// the held-out set is the clean form of generalization — the semantic
/// codec must retrieve a *near-neighbor paraphrase* from the codebook, not
/// a literal match.
pub fn build_corpus_split(held_out_fraction: f64, seed: u64) -> (Vec<String>, Vec<String>) {
    use rand::seq::SliceRandom;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let all = build_corpus();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut indices: Vec<usize> = (0..all.len()).collect();
    indices.shuffle(&mut rng);
    let n_held = (all.len() as f64 * held_out_fraction) as usize;
    let held_set: std::collections::HashSet<usize> =
        indices.iter().take(n_held).copied().collect();
    let mut codebook = Vec::with_capacity(all.len() - n_held);
    let mut held = Vec::with_capacity(n_held);
    for (i, s) in all.into_iter().enumerate() {
        if held_set.contains(&i) {
            held.push(s);
        } else {
            codebook.push(s);
        }
    }
    (codebook, held)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_corpus_is_large_and_diverse() {
        let c = build_corpus();
        assert!(c.len() > 3000, "real corpus too small: {}", c.len());
        // Diversity: sample across the whole corpus so we don't just see one
        // template family; expect thousands of unique bigrams total.
        let mut bigrams = std::collections::HashSet::new();
        let step = (c.len() / 400).max(1);
        for s in c.iter().step_by(step) {
            let toks: Vec<&str> = s.split_whitespace().collect();
            for w in toks.windows(2) {
                bigrams.insert((w[0].to_string(), w[1].to_string()));
            }
        }
        assert!(bigrams.len() > 600, "corpus bigram diversity too low: {}", bigrams.len());
        eprintln!("corpus: {} sentences, {} unique bigrams (sampled)", c.len(), bigrams.len());
    }

    #[test]
    fn corpus_split_is_disjoint_and_size_consistent() {
        let (cb, held) = build_corpus_split(0.2, 42);
        assert!(!cb.is_empty() && !held.is_empty());
        let cb_set: std::collections::HashSet<_> = cb.iter().collect();
        for s in &held {
            assert!(!cb_set.contains(s), "overlap: {s}");
        }
        assert_eq!(cb.len() + held.len(), build_corpus().len());
        // ~20% held out
        let frac = held.len() as f64 / (cb.len() + held.len()) as f64;
        assert!((frac - 0.2).abs() < 0.01, "frac={frac}");
    }
}
