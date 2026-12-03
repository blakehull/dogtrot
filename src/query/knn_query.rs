use std::fmt;

use common::{BitSet, OwnedBytes};

use crate::docset::TERMINATED;
use crate::index::{SegmentId, SegmentReader};
use crate::query::explanation::does_not_match;
use crate::query::{EnableScoring, Explanation, Query, Scorer, Weight};
use crate::schema::{Field, FieldType};
use crate::vector::hnsw::search_knn;
use crate::vector::{
    vector_fields_in_schema, VectorColumn, VectorMetric, VectorReader, DEFAULT_HNSW_EF,
    DEFAULT_HNSW_OVERSAMPLE, DEFAULT_KNN_K, VECTOR_TYPE_NAME,
};
use crate::{DocId, DocSet, Score, TantivyError};

/// k-nearest-neighbor query over a dense vector field.
///
/// Each segment walks a USearch HNSW graph, then rescores those candidates with the field's
/// exact metric (cosine, inner product, or negative squared L2). Segments with at most a few
/// thousand accepted documents are scored exactly instead.
///
/// [`with_k`](Self::with_k) is how many neighbors come back from each segment. [`TopDocs`](crate::collector::TopDocs)
/// still picks the global top. A lexical query passed to [`with_filter`](Self::with_filter)
/// only decides membership.
///
/// Requires [`VectorPlugin`](crate::vector::VectorPlugin) to be registered on the index.
pub struct KnnQuery {
    field: Field,
    vector: Vec<f32>,
    k: usize,
    ef: usize,
    oversample: usize,
    filter: Option<Box<dyn Query>>,
}

impl Clone for KnnQuery {
    fn clone(&self) -> Self {
        KnnQuery {
            field: self.field,
            vector: self.vector.clone(),
            k: self.k,
            ef: self.ef,
            oversample: self.oversample,
            filter: self.filter.as_ref().map(|query| query.box_clone()),
        }
    }
}

impl KnnQuery {
    /// Creates a knn query over `field` with the given query vector.
    ///
    /// Returns [`DEFAULT_KNN_K`](crate::vector::DEFAULT_KNN_K) neighbors per segment.
    pub fn new(field: Field, vector: Vec<f32>) -> Self {
        KnnQuery {
            field,
            vector,
            k: DEFAULT_KNN_K,
            ef: DEFAULT_HNSW_EF,
            oversample: DEFAULT_HNSW_OVERSAMPLE,
            filter: None,
        }
    }

    /// How many neighbors to return from each segment.
    ///
    /// # Panics
    ///
    /// Panics if `k` is 0.
    #[must_use]
    pub fn with_k(mut self, k: usize) -> Self {
        assert!(k > 0, "knn k must be greater than 0");
        self.k = k;
        self
    }

    /// HNSW search beam. Larger values raise recall and latency.
    ///
    /// # Panics
    ///
    /// Panics if `ef` is 0.
    #[must_use]
    pub fn with_ef(mut self, ef: usize) -> Self {
        assert!(ef > 0, "hnsw ef must be greater than 0");
        self.ef = ef;
        self
    }

    /// How many graph hits are exact-rescored for each neighbor kept.
    ///
    /// # Panics
    ///
    /// Panics if `oversample` is 0.
    #[must_use]
    pub fn with_oversample(mut self, oversample: usize) -> Self {
        assert!(oversample > 0, "hnsw oversample must be greater than 0");
        self.oversample = oversample;
        self
    }

    /// Restricts candidates to documents matching `filter`.
    ///
    /// The filter only decides membership; scores come from vector similarity.
    /// A selective filter is scanned exactly.
    #[must_use]
    pub fn with_filter(mut self, filter: Box<dyn Query>) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Field this query searches.
    pub fn field(&self) -> Field {
        self.field
    }

    /// Query vector.
    pub fn vector(&self) -> &[f32] {
        &self.vector
    }
}

impl fmt::Debug for KnnQuery {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KnnQuery")
            .field("field", &self.field)
            .field("dim", &self.vector.len())
            .field("k", &self.k)
            .field("ef", &self.ef)
            .field("oversample", &self.oversample)
            .field("filter", &self.filter)
            .finish()
    }
}

impl Query for KnnQuery {
    fn weight(&self, enable_scoring: EnableScoring<'_>) -> crate::Result<Box<dyn Weight>> {
        let searcher = enable_scoring.searcher().ok_or_else(|| {
            TantivyError::InvalidArgument(
                "KnnQuery requires a Searcher (it cannot be weighted from a schema alone)"
                    .to_string(),
            )
        })?;
        let entry = searcher.schema().get_field_entry(self.field);
        match entry.field_type() {
            FieldType::Custom(options) if options.type_name() == VECTOR_TYPE_NAME => {}
            _ => {
                return Err(TantivyError::InvalidArgument(format!(
                    "field {:?} is not a vector field",
                    entry.name()
                )));
            }
        }
        let declared = vector_fields_in_schema(searcher.schema())?
            .into_iter()
            .find(|(field, _)| *field == self.field)
            .map(|(_, options)| options)
            .ok_or_else(|| {
                TantivyError::InvalidArgument("vector field is missing from the schema".to_string())
            })?;
        if declared.dim() as usize != self.vector.len() {
            return Err(TantivyError::InvalidArgument(format!(
                "knn query dimension {} does not match field dimension {}",
                self.vector.len(),
                declared.dim()
            )));
        }
        let filter_weight = match &self.filter {
            Some(filter) => Some(filter.weight(enable_scoring.scoring_disabled())?),
            None => None,
        };
        let mut segments = Vec::with_capacity(searcher.segment_readers().len());
        for reader in searcher.segment_readers() {
            let vector_reader = VectorReader::open(reader)?;
            segments.push(SegmentVectors {
                segment_id: reader.segment_id(),
                max_doc: vector_reader.max_doc(),
                column: vector_reader.column(self.field).cloned(),
                hnsw: vector_reader.hnsw(self.field).cloned(),
            });
        }
        Ok(Box::new(KnnWeight {
            vector: self.vector.clone(),
            query_norm: l2_norm(&self.vector),
            k: self.k,
            ef: self.ef,
            oversample: self.oversample,
            metric: declared.metric_kind(),
            filter_weight,
            segments,
        }))
    }
}

fn l2_norm(vector: &[f32]) -> f32 {
    vector.iter().map(|value| value * value).sum::<f32>().sqrt()
}

struct SegmentVectors {
    segment_id: SegmentId,
    max_doc: u32,
    column: Option<VectorColumn>,
    hnsw: Option<OwnedBytes>,
}

struct KnnWeight {
    vector: Vec<f32>,
    query_norm: f32,
    k: usize,
    ef: usize,
    oversample: usize,
    metric: VectorMetric,
    filter_weight: Option<Box<dyn Weight>>,
    segments: Vec<SegmentVectors>,
}

impl Weight for KnnWeight {
    fn scorer(&self, reader: &SegmentReader, boost: Score) -> crate::Result<Box<dyn Scorer>> {
        let Some(segment) = self
            .segments
            .iter()
            .find(|segment| segment.segment_id == reader.segment_id())
        else {
            return Ok(Box::new(crate::query::EmptyScorer));
        };
        let Some(column) = segment.column.clone() else {
            return Ok(Box::new(crate::query::EmptyScorer));
        };
        let allowed = match &self.filter_weight {
            Some(filter) => {
                let mut scorer = filter.scorer(reader, 1.0)?;
                let mut allowed = BitSet::with_max_value(segment.max_doc);
                let mut doc = scorer.doc();
                while doc != TERMINATED && doc < segment.max_doc {
                    allowed.insert(doc);
                    doc = scorer.advance();
                }
                Some(allowed)
            }
            None => None,
        };
        let hits = search_knn(
            &column,
            segment.hnsw.as_ref(),
            &self.vector,
            self.query_norm,
            self.k,
            self.ef,
            self.oversample,
            segment.max_doc,
            reader.alive_bitset(),
            allowed.as_ref(),
        )?;
        let mut scored = Vec::with_capacity(hits.len());
        for (doc, score) in hits {
            scored.push((doc, score * boost));
        }
        Ok(Box::new(KnnScorer {
            hits: scored,
            cursor: 0,
        }))
    }

    fn explain(&self, reader: &SegmentReader, doc: DocId) -> crate::Result<Explanation> {
        let mut scorer = self.scorer(reader, 1.0)?;
        if scorer.doc() > doc || scorer.seek(doc) != doc {
            return Err(does_not_match(doc));
        }
        let score = scorer.score();
        Ok(Explanation::new_with_string(
            format!("Knn {:?}", self.metric),
            score,
        ))
    }
}

struct KnnScorer {
    /// Hits in ascending doc id order.
    hits: Vec<(DocId, Score)>,
    cursor: usize,
}

impl KnnScorer {
    fn current(&self) -> DocId {
        self.hits
            .get(self.cursor)
            .map(|(doc, _)| *doc)
            .unwrap_or(TERMINATED)
    }
}

impl DocSet for KnnScorer {
    fn advance(&mut self) -> DocId {
        if self.cursor < self.hits.len() {
            self.cursor += 1;
        }
        self.current()
    }

    fn seek(&mut self, target: DocId) -> DocId {
        if self.current() < target {
            let tail = self.cursor.min(self.hits.len());
            let offset = self.hits[tail..].partition_point(|(doc, _)| *doc < target);
            self.cursor = tail + offset;
        }
        self.current()
    }

    fn doc(&self) -> DocId {
        self.current()
    }

    fn size_hint(&self) -> u32 {
        self.hits.len().saturating_sub(self.cursor) as u32
    }
}

impl Scorer for KnnScorer {
    fn score(&mut self) -> Score {
        self.hits
            .get(self.cursor)
            .map(|(_, score)| *score)
            .unwrap_or(0.0)
    }
}
