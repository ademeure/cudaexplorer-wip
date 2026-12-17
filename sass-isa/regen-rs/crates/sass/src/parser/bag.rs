// Copyright (c) 2026 Aroun Demeure
//! Deterministic insertion-ordered token multiset for modifier accounting.

/// Insertion-ordered multiset mapping modifier tokens to signed counts.
#[derive(Debug, Clone, Default)]
pub struct TokenBag {
    entries: Vec<(String, i64)>,
}

impl TokenBag {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a bag from an ordered slice of modifier tokens.
    pub fn from_items(items: &[String]) -> Self {
        let mut bag = Self::new();
        bag.update(items);
        bag
    }

    /// Build a bag by splitting a dot-separated modifier string (empty string -> empty bag).
    pub fn from_dotted(s: &str) -> Self {
        let mut bag = Self::new();
        if !s.is_empty() {
            for part in s.split('.') {
                bag.add(part, 1);
            }
        }
        bag
    }

    /// Build a bag from explicit `(token, count)` pairs, folding duplicates in first-seen order.
    pub fn from_counts(counts: Vec<(String, i64)>) -> Self {
        let mut bag = Self::new();
        for (k, v) in counts {
            bag.add(&k, v);
        }
        bag
    }

    /// Current count for `key` (0 if absent).
    #[inline]
    pub fn get(&self, key: &str) -> i64 {
        self.entries
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, c)| *c)
            .unwrap_or(0)
    }

    /// Add `delta` to `key`'s count, appending at the end if `key` was absent.
    #[inline]
    pub fn add(&mut self, key: &str, delta: i64) {
        if let Some((_, c)) = self.entries.iter_mut().find(|(k, _)| k == key) {
            *c += delta;
        } else {
            self.entries.push((key.to_string(), delta));
        }
    }

    /// Increment counts for every token in `items`.
    pub fn update(&mut self, items: &[String]) {
        for item in items {
            self.add(item, 1);
        }
    }

    /// Positive difference `self - other` preserving `self`'s insertion order, plus negated
    /// negative counts from `other` for keys absent from `self`.
    pub fn sub(&self, other: &TokenBag) -> TokenBag {
        let mut out = TokenBag::new();
        for (k, c) in &self.entries {
            let n = c - other.get(k);
            if n > 0 {
                out.entries.push((k.clone(), n));
            }
        }
        for (k, c) in &other.entries {
            if *c < 0 && !self.entries.iter().any(|(sk, _)| sk == k) {
                out.entries.push((k.clone(), -c));
            }
        }
        out
    }

    /// Iterate `(token, count)` pairs in first-occurrence order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, i64)> {
        self.entries.iter().map(|(k, c)| (k.as_str(), *c))
    }

    pub fn into_counts(self) -> Vec<(String, i64)> {
        self.entries
    }
}

/// Multiset equality ignoring keys with zero count.
impl PartialEq for TokenBag {
    fn eq(&self, other: &Self) -> bool {
        self.entries.iter().all(|(k, c)| other.get(k) == *c)
            && other.entries.iter().all(|(k, c)| self.get(k) == *c)
    }
}

impl Eq for TokenBag {}
