//! Deterministic, model-independent primitives for CitationGuard.
//!
//! The Python layer owns PDF extraction and pretrained model inference. This
//! crate owns reproducible ranking logic so the same evidence ordering can be
//! reused by a CLI, a service, or a future Python binding.

use std::collections::{HashMap, HashSet};

pub fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Compute Okapi BM25 scores for a query over a document collection.
pub fn bm25_scores(query: &str, documents: &[String], k1: f64, b: f64) -> Vec<f64> {
    let tokenized: Vec<Vec<String>> = documents.iter().map(|d| tokenize(d)).collect();
    let avgdl = tokenized.iter().map(|d| d.len() as f64).sum::<f64>()
        / tokenized.len().max(1) as f64;
    let mut document_frequency: HashMap<&str, usize> = HashMap::new();
    for document in &tokenized {
        let unique: HashSet<&str> = document.iter().map(String::as_str).collect();
        for term in unique {
            *document_frequency.entry(term).or_default() += 1;
        }
    }
    let query_terms = tokenize(query);
    let n = documents.len() as f64;
    tokenized.iter().map(|document| {
        let length = document.len() as f64;
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for term in document { *tf.entry(term.as_str()).or_default() += 1; }
        query_terms.iter().map(|term| {
            let frequency = *tf.get(term.as_str()).unwrap_or(&0) as f64;
            if frequency == 0.0 { return 0.0; }
            let df = *document_frequency.get(term.as_str()).unwrap_or(&0) as f64;
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
            idf * frequency * (k1 + 1.0)
                / (frequency + k1 * (1.0 - b + b * length / avgdl.max(1.0)))
        }).sum()
    }).collect()
}

/// Fuse zero-based dense and lexical rankings using reciprocal rank fusion.
pub fn rrf_fuse(dense: &[usize], lexical: &[usize], rrf_k: usize, top_k: usize) -> Vec<usize> {
    let mut scores: HashMap<usize, f64> = HashMap::new();
    for (rank, id) in dense.iter().enumerate() {
        *scores.entry(*id).or_default() += 1.0 / (rrf_k + rank + 1) as f64;
    }
    for (rank, id) in lexical.iter().enumerate() {
        *scores.entry(*id).or_default() += 1.0 / (rrf_k + rank + 1) as f64;
    }
    let mut ranked: Vec<(usize, f64)> = scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
    ranked.into_iter().take(top_k).map(|(id, _)| id).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bm25_prefers_exact_match() {
        let docs = vec!["DPR uses dense retrieval".into(), "BM25 uses term frequency".into()];
        let scores = bm25_scores("DPR dense retrieval", &docs, 1.2, 0.75);
        assert!(scores[0] > scores[1]);
    }

    #[test]
    fn rrf_is_deterministic() {
        assert_eq!(rrf_fuse(&[0, 1], &[1, 0], 60, 2), vec![0, 1]);
    }
}
