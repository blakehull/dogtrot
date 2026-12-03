use std::fmt;

use crate::docset::TERMINATED;
use crate::index::{SegmentId, SegmentReader};
use crate::query::all_query::AllScorer;
use crate::query::explanation::does_not_match;
use crate::query::{EnableScoring, Explanation, Query, Scorer, Weight};
use crate::schema::{Field, FieldType};
use crate::vector::{
    vector_fields_in_schema, VectorColumn, VectorMetric, VectorReader, VECTOR_TYPE_NAME,
};
use crate::{DocId, DocSet, Score, TantivyError};

/// Exact k-nearest-neighbor query over a dense vector field.
///
/// The query matches every document that stored a vector on the field (and, if a filter is set,
/// that also matches the filter). Scores are cosine similarity, inner product, or negative
/// squared L2, according to the field's [`VectorMetric`].
///
/// Use [`TopDocs`](crate::collector::TopDocs) to keep the closest documents. Combine with a
/// lexical query via [`with_filter`](Self::with_filter) to restrict the candidate set.
///
/// Requires [`VectorPlugin`](crate::vector::VectorPlugin) to be registered on the index.
pub struct KnnQuery {
    field: Field,
    vector: Vec<f32>,
    filter: Option<Box<dyn Query>>,
}

impl Clone for KnnQuery {
    fn clone(&self) -> Self {
        KnnQuery {
            field: self.field,
            vector: self.vector.clone(),
            filter: self.filter.as_ref().map(|query| query.box_clone()),
        }
    }
}

impl KnnQuery {
    /// Creates a knn query over `field` with the given query vector.
    pub fn new(field: Field, vector: Vec<f32>) -> Self {
        KnnQuery {
            field,
            vector,
            filter: None,
        }
    }

    /// Restricts candidates to documents matching `filter`.
    ///
    /// The filter only decides membership; scores come from vector similarity.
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
        let mut columns = Vec::with_capacity(searcher.segment_readers().len());
        for reader in searcher.segment_readers() {
            let vector_reader = VectorReader::open(reader)?;
            columns.push((
                reader.segment_id(),
                vector_reader.column(self.field).cloned(),
            ));
        }
        Ok(Box::new(KnnWeight {
            field: self.field,
            vector: self.vector.clone(),
            query_norm: l2_norm(&self.vector),
            metric: declared.metric_kind(),
            filter_weight,
            columns,
        }))
    }
}

fn l2_norm(vector: &[f32]) -> f32 {
    vector.iter().map(|value| value * value).sum::<f32>().sqrt()
}

struct KnnWeight {
    field: Field,
    vector: Vec<f32>,
    query_norm: f32,
    metric: VectorMetric,
    filter_weight: Option<Box<dyn Weight>>,
    columns: Vec<(SegmentId, Option<VectorColumn>)>,
}

impl Weight for KnnWeight {
    fn scorer(&self, reader: &SegmentReader, boost: Score) -> crate::Result<Box<dyn Scorer>> {
        let Some(column) = self
            .columns
            .iter()
            .find(|(segment_id, _)| *segment_id == reader.segment_id())
            .and_then(|(_, column)| column.clone())
        else {
            return Ok(Box::new(crate::query::EmptyScorer));
        };
        let inner: Box<dyn Scorer> = match &self.filter_weight {
            Some(filter) => filter.scorer(reader, 1.0)?,
            None => Box::new(AllScorer::new(reader.max_doc())),
        };
        let mut scorer = KnnScorer {
            inner,
            column,
            query: self.vector.clone(),
            query_norm: self.query_norm,
            boost,
            doc: TERMINATED,
        };
        scorer.skip_to_vector(true);
        Ok(Box::new(scorer))
    }

    fn explain(&self, reader: &SegmentReader, doc: DocId) -> crate::Result<Explanation> {
        let mut scorer = self.scorer(reader, 1.0)?;
        if scorer.doc() > doc || scorer.seek(doc) != doc {
            return Err(does_not_match(doc));
        }
        let score = scorer.score();
        Ok(Explanation::new_with_string(
            format!("Knn {:?} on field {:?}", self.metric, self.field),
            score,
        ))
    }
}

struct KnnScorer {
    inner: Box<dyn Scorer>,
    column: VectorColumn,
    query: Vec<f32>,
    query_norm: f32,
    boost: Score,
    doc: DocId,
}

impl KnnScorer {
    fn skip_to_vector(&mut self, include_current: bool) -> DocId {
        let mut doc = if include_current {
            self.inner.doc()
        } else {
            self.inner.advance()
        };
        while doc != TERMINATED {
            if self.column.has_vector(doc) {
                self.doc = doc;
                return doc;
            }
            doc = self.inner.advance();
        }
        self.doc = TERMINATED;
        TERMINATED
    }
}

impl DocSet for KnnScorer {
    fn advance(&mut self) -> DocId {
        self.skip_to_vector(false)
    }

    fn seek(&mut self, target: DocId) -> DocId {
        let inner_doc = self.inner.seek(target);
        if inner_doc == TERMINATED {
            self.doc = TERMINATED;
            return TERMINATED;
        }
        if self.column.has_vector(inner_doc) {
            self.doc = inner_doc;
            return inner_doc;
        }
        self.skip_to_vector(false)
    }

    fn doc(&self) -> DocId {
        self.doc
    }

    fn size_hint(&self) -> u32 {
        self.inner.size_hint()
    }
}

impl Scorer for KnnScorer {
    fn score(&mut self) -> Score {
        if self.doc == TERMINATED {
            return 0.0;
        }
        self.column
            .similarity(self.doc, &self.query, self.query_norm)
            * self.boost
    }
}
