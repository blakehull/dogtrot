//! Dense vector fields and exact k-nearest-neighbor search.
//!
//! Register [`VectorPlugin`](crate::vector::VectorPlugin) on the index, declare a vector field with
//! [`SchemaBuilder::add_vector_field`](crate::schema::SchemaBuilder::add_vector_field), and search
//! with [`KnnQuery`](crate::query::KnnQuery).
//!
//! Vectors are stored in a per-segment `.vec` file (one packed `f32` column per field). Search is
//! exact cosine / dot / L2 over alive documents. Approximate search can replace the scan behind
//! the same query API later.
//!
//! ```
//! use tantivy::collector::TopDocs;
//! use tantivy::query::KnnQuery;
//! use tantivy::schema::{Schema, STORED, TEXT};
//! use tantivy::vector::VectorOptions;
//! use tantivy::{Index, IndexWriter, TantivyDocument};
//!
//! # fn main() -> tantivy::Result<()> {
//! let mut schema_builder = Schema::builder();
//! let title = schema_builder.add_text_field("title", TEXT | STORED);
//! let embedding = schema_builder.add_vector_field("embedding", VectorOptions::new(2));
//! let schema = schema_builder.build();
//!
//! let index = Index::builder()
//!     .schema(schema)
//!     .with_vector_search()
//!     .create_in_ram()?;
//!
//! let mut writer: IndexWriter = index.writer(15_000_000)?;
//! let mut doc = TantivyDocument::new();
//! doc.add_text(title, "red");
//! doc.add_vector(embedding, &[1.0, 0.0]);
//! writer.add_document(doc)?;
//! writer.commit()?;
//!
//! let searcher = index.reader()?.searcher();
//! let top = searcher.search(
//!     &KnnQuery::new(embedding, vec![0.9, 0.1]),
//!     &TopDocs::with_limit(1).order_by_score(),
//! )?;
//! assert_eq!(top.len(), 1);
//! # Ok(())
//! # }
//! ```

mod codec;
mod plugin;
mod reader;

pub use self::codec::VectorColumn;
pub use self::plugin::VectorPlugin;
pub use self::reader::VectorReader;

use crate::schema::{FieldType, Schema, SchemaBuilder};
use crate::TantivyError;

/// Custom field `type_name` consumed by [`VectorPlugin`].
pub const VECTOR_TYPE_NAME: &str = "vec";

/// Segment file extension written by [`VectorPlugin`].
pub const VECTOR_EXTENSION: &str = "vec";

/// Distance / similarity used to score a vector field.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum VectorMetric {
    /// Cosine similarity. Higher is closer. The query vector is L2-normalized at search time.
    #[default]
    Cosine,
    /// Inner product. Higher is closer.
    Dot,
    /// Negative squared Euclidean distance. Higher (less negative) is closer.
    L2,
}

impl VectorMetric {
    fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(VectorMetric::Cosine),
            1 => Some(VectorMetric::Dot),
            2 => Some(VectorMetric::L2),
            _ => None,
        }
    }

    fn to_code(self) -> u8 {
        match self {
            VectorMetric::Cosine => 0,
            VectorMetric::Dot => 1,
            VectorMetric::L2 => 2,
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        match name {
            "cosine" => Some(VectorMetric::Cosine),
            "dot" => Some(VectorMetric::Dot),
            "l2" => Some(VectorMetric::L2),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            VectorMetric::Cosine => "cosine",
            VectorMetric::Dot => "dot",
            VectorMetric::L2 => "l2",
        }
    }
}

/// Options for a dense vector field.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorOptions {
    dim: u32,
    metric: VectorMetric,
}

impl VectorOptions {
    /// Creates options for a vector field of the given dimension.
    ///
    /// The default metric is [`VectorMetric::Cosine`].
    ///
    /// # Panics
    ///
    /// Panics if `dim` is 0.
    pub fn new(dim: u32) -> Self {
        assert!(dim > 0, "vector dimension must be greater than 0");
        VectorOptions {
            dim,
            metric: VectorMetric::Cosine,
        }
    }

    /// Sets the similarity metric.
    #[must_use]
    pub fn metric(mut self, metric: VectorMetric) -> Self {
        self.metric = metric;
        self
    }

    /// Dimension of each vector.
    pub fn dim(&self) -> u32 {
        self.dim
    }

    /// Similarity metric.
    pub fn metric_kind(&self) -> VectorMetric {
        self.metric
    }

    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "dim": self.dim,
            "metric": self.metric.as_str(),
        })
    }

    fn from_params(params: &serde_json::Value) -> crate::Result<Self> {
        let dim = params
            .get("dim")
            .and_then(|value| value.as_u64())
            .ok_or_else(|| {
                TantivyError::InvalidArgument(
                    "vector field params must include a positive integer `dim`".to_string(),
                )
            })?;
        if dim == 0 || dim > u32::MAX as u64 {
            return Err(TantivyError::InvalidArgument(format!(
                "vector field dim {dim} is out of range"
            )));
        }
        let metric = match params.get("metric") {
            None => VectorMetric::Cosine,
            Some(value) => {
                let name = value.as_str().ok_or_else(|| {
                    TantivyError::InvalidArgument(
                        "vector field `metric` must be a string".to_string(),
                    )
                })?;
                VectorMetric::from_name(name).ok_or_else(|| {
                    TantivyError::InvalidArgument(format!(
                        "unknown vector metric `{name}`, expected cosine, dot, or l2"
                    ))
                })?
            }
        };
        Ok(VectorOptions {
            dim: dim as u32,
            metric,
        })
    }
}

impl From<u32> for VectorOptions {
    fn from(dim: u32) -> Self {
        VectorOptions::new(dim)
    }
}

/// Packs `f32` values as little-endian bytes for [`TantivyDocument::add_custom`](crate::TantivyDocument::add_custom).
pub fn f32_slice_to_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

pub(crate) fn le_bytes_to_f32_vec(bytes: &[u8]) -> crate::Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(TantivyError::InvalidArgument(format!(
            "vector payload length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(out)
}

pub(crate) fn vector_fields_in_schema(
    schema: &Schema,
) -> crate::Result<Vec<(crate::schema::Field, VectorOptions)>> {
    let mut fields = Vec::new();
    for (field, entry) in schema.fields() {
        match entry.field_type() {
            FieldType::Custom(options) if options.type_name() == VECTOR_TYPE_NAME => {
                fields.push((field, VectorOptions::from_params(options.params())?));
            }
            _ => {}
        }
    }
    Ok(fields)
}

impl SchemaBuilder {
    /// Adds a dense vector field consumed by [`VectorPlugin`].
    ///
    /// Populate values with [`TantivyDocument::add_vector`](crate::TantivyDocument::add_vector).
    pub fn add_vector_field<T: Into<VectorOptions>>(
        &mut self,
        field_name: &str,
        options: T,
    ) -> crate::schema::Field {
        let options = options.into();
        self.add_custom_field(field_name, VECTOR_TYPE_NAME, options.to_json())
    }
}

impl crate::TantivyDocument {
    /// Adds a dense `f32` vector to a vector field.
    ///
    /// The slice is stored as little-endian bytes. [`VectorPlugin`] checks the length against
    /// the field's configured dimension at index time.
    pub fn add_vector(&mut self, field: crate::schema::Field, vector: &[f32]) {
        self.add_custom(field, &f32_slice_to_le_bytes(vector));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collector::TopDocs;
    use crate::indexer::NoMergePolicy;
    use crate::query::{KnnQuery, QueryParser, TermQuery};
    use crate::schema::{IndexRecordOption, Schema, Term, Value, STORED, STRING, TEXT};
    use crate::{Index, IndexWriter, TantivyDocument};

    fn build_index() -> crate::Result<(
        Index,
        crate::schema::Field,
        crate::schema::Field,
        crate::schema::Field,
    )> {
        let mut schema_builder = Schema::builder();
        let id = schema_builder.add_text_field("id", STRING | STORED);
        let title = schema_builder.add_text_field("title", TEXT | STORED);
        let embedding = schema_builder.add_vector_field("embedding", VectorOptions::new(2));
        let schema = schema_builder.build();
        let index = Index::builder()
            .schema(schema)
            .with_vector_search()
            .create_in_ram()?;
        Ok((index, id, title, embedding))
    }

    fn add_doc(
        writer: &mut IndexWriter,
        id: crate::schema::Field,
        title: crate::schema::Field,
        embedding: crate::schema::Field,
        id_val: &str,
        title_val: &str,
        vector: &[f32],
    ) -> crate::Result<()> {
        let mut doc = TantivyDocument::new();
        doc.add_text(id, id_val);
        doc.add_text(title, title_val);
        doc.add_vector(embedding, vector);
        writer.add_document(doc)?;
        Ok(())
    }

    #[test]
    fn test_knn_finds_nearest_cosine() -> crate::Result<()> {
        let (index, id, title, embedding) = build_index()?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        add_doc(&mut writer, id, title, embedding, "a", "east", &[1.0, 0.0])?;
        add_doc(&mut writer, id, title, embedding, "b", "north", &[0.0, 1.0])?;
        add_doc(
            &mut writer,
            id,
            title,
            embedding,
            "c",
            "northeast",
            &[0.7, 0.7],
        )?;
        writer.commit()?;

        let searcher = index.reader()?.searcher();
        let top = searcher.search(
            &KnnQuery::new(embedding, vec![1.0, 0.1]),
            &TopDocs::with_limit(2).order_by_score(),
        )?;
        assert_eq!(top.len(), 2);
        let first: TantivyDocument = searcher.doc(top[0].1)?;
        assert_eq!(first.get_first(id).and_then(|v| v.as_str()), Some("a"));
        assert!(top[0].0 > top[1].0);
        Ok(())
    }

    #[test]
    fn test_knn_with_lexical_filter() -> crate::Result<()> {
        let (index, id, title, embedding) = build_index()?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        add_doc(
            &mut writer,
            id,
            title,
            embedding,
            "a",
            "red apple",
            &[1.0, 0.0],
        )?;
        add_doc(
            &mut writer,
            id,
            title,
            embedding,
            "b",
            "blue berry",
            &[0.99, 0.01],
        )?;
        add_doc(
            &mut writer,
            id,
            title,
            embedding,
            "c",
            "red cherry",
            &[0.0, 1.0],
        )?;
        writer.commit()?;

        let searcher = index.reader()?.searcher();
        let parser = QueryParser::for_index(&index, vec![title]);
        let filter = parser.parse_query("red")?;
        let query = KnnQuery::new(embedding, vec![1.0, 0.0]).with_filter(filter);
        let top = searcher.search(&query, &TopDocs::with_limit(2).order_by_score())?;
        assert_eq!(top.len(), 2);
        let first: TantivyDocument = searcher.doc(top[0].1)?;
        assert_eq!(first.get_first(id).and_then(|v| v.as_str()), Some("a"));
        let second: TantivyDocument = searcher.doc(top[1].1)?;
        assert_eq!(second.get_first(id).and_then(|v| v.as_str()), Some("c"));
        Ok(())
    }

    #[test]
    fn test_knn_skips_deleted_docs() -> crate::Result<()> {
        let (index, id, title, embedding) = build_index()?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        add_doc(
            &mut writer,
            id,
            title,
            embedding,
            "keep",
            "keep",
            &[1.0, 0.0],
        )?;
        add_doc(
            &mut writer,
            id,
            title,
            embedding,
            "drop",
            "drop",
            &[0.99, 0.01],
        )?;
        writer.commit()?;
        writer.delete_term(Term::from_field_text(id, "drop"));
        writer.commit()?;

        let searcher = index.reader()?.searcher();
        let top = searcher.search(
            &KnnQuery::new(embedding, vec![1.0, 0.0]),
            &TopDocs::with_limit(5).order_by_score(),
        )?;
        assert_eq!(top.len(), 1);
        let doc: TantivyDocument = searcher.doc(top[0].1)?;
        assert_eq!(doc.get_first(id).and_then(|v| v.as_str()), Some("keep"));
        Ok(())
    }

    #[test]
    fn test_knn_merge_preserves_vectors() -> crate::Result<()> {
        let (index, id, title, embedding) = build_index()?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        writer.set_merge_policy(Box::new(NoMergePolicy));
        add_doc(&mut writer, id, title, embedding, "a", "a", &[1.0, 0.0])?;
        writer.commit()?;
        add_doc(&mut writer, id, title, embedding, "b", "b", &[0.0, 1.0])?;
        writer.commit()?;
        writer.merge(&index.searchable_segment_ids()?).wait()?;

        let searcher = index.reader()?.searcher();
        assert_eq!(searcher.segment_readers().len(), 1);
        let top = searcher.search(
            &KnnQuery::new(embedding, vec![0.0, 1.0]),
            &TopDocs::with_limit(1).order_by_score(),
        )?;
        let doc: TantivyDocument = searcher.doc(top[0].1)?;
        assert_eq!(doc.get_first(id).and_then(|v| v.as_str()), Some("b"));
        Ok(())
    }

    #[test]
    fn test_knn_missing_vector_is_skipped() -> crate::Result<()> {
        let (index, id, title, embedding) = build_index()?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        add_doc(&mut writer, id, title, embedding, "has", "has", &[1.0, 0.0])?;
        let mut missing = TantivyDocument::new();
        missing.add_text(id, "no-vec");
        missing.add_text(title, "no-vec");
        writer.add_document(missing)?;
        writer.commit()?;

        let searcher = index.reader()?.searcher();
        let top = searcher.search(
            &KnnQuery::new(embedding, vec![1.0, 0.0]),
            &TopDocs::with_limit(10).order_by_score(),
        )?;
        assert_eq!(top.len(), 1);
        Ok(())
    }

    #[test]
    fn test_knn_wrong_dimension_rejected() -> crate::Result<()> {
        let (index, id, title, embedding) = build_index()?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        let mut doc = TantivyDocument::new();
        doc.add_text(id, "bad");
        doc.add_text(title, "bad");
        doc.add_vector(embedding, &[1.0, 0.0, 0.0]);
        writer.add_document(doc)?;
        let err = writer.commit().unwrap_err();
        assert!(
            format!("{err}").to_lowercase().contains("dimension"),
            "expected a dimension error, got {err}"
        );
        Ok(())
    }

    #[test]
    fn test_knn_dot_metric() -> crate::Result<()> {
        let mut schema_builder = Schema::builder();
        let embedding = schema_builder
            .add_vector_field("embedding", VectorOptions::new(2).metric(VectorMetric::Dot));
        let schema = schema_builder.build();
        let index = Index::builder()
            .schema(schema)
            .with_vector_search()
            .create_in_ram()?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        let mut small = TantivyDocument::new();
        small.add_vector(embedding, &[1.0, 0.0]);
        writer.add_document(small)?;
        let mut large = TantivyDocument::new();
        large.add_vector(embedding, &[10.0, 0.0]);
        writer.add_document(large)?;
        writer.commit()?;

        let searcher = index.reader()?.searcher();
        let top = searcher.search(
            &KnnQuery::new(embedding, vec![1.0, 0.0]),
            &TopDocs::with_limit(1).order_by_score(),
        )?;
        // Dot product prefers the longer vector.
        assert_eq!(top[0].1.doc_id, 1);
        Ok(())
    }

    #[test]
    fn test_vector_options_json_roundtrip() {
        let options = VectorOptions::new(768).metric(VectorMetric::L2);
        let parsed = VectorOptions::from_params(&options.to_json()).unwrap();
        assert_eq!(parsed, options);
    }

    #[test]
    fn test_knn_term_filter_query() -> crate::Result<()> {
        let (index, id, title, embedding) = build_index()?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        add_doc(&mut writer, id, title, embedding, "a", "foo", &[1.0, 0.0])?;
        add_doc(&mut writer, id, title, embedding, "b", "bar", &[0.9, 0.1])?;
        writer.commit()?;

        let filter = Box::new(TermQuery::new(
            Term::from_field_text(title, "bar"),
            IndexRecordOption::Basic,
        ));
        let searcher = index.reader()?.searcher();
        let top = searcher.search(
            &KnnQuery::new(embedding, vec![1.0, 0.0]).with_filter(filter),
            &TopDocs::with_limit(5).order_by_score(),
        )?;
        assert_eq!(top.len(), 1);
        let doc: TantivyDocument = searcher.doc(top[0].1)?;
        assert_eq!(doc.get_first(id).and_then(|v| v.as_str()), Some("b"));
        Ok(())
    }

    #[test]
    fn test_knn_l2_metric() -> crate::Result<()> {
        let mut schema_builder = Schema::builder();
        let embedding = schema_builder
            .add_vector_field("embedding", VectorOptions::new(2).metric(VectorMetric::L2));
        let schema = schema_builder.build();
        let index = Index::builder()
            .schema(schema)
            .with_vector_search()
            .create_in_ram()?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        let mut near = TantivyDocument::new();
        near.add_vector(embedding, &[0.0, 0.0]);
        writer.add_document(near)?;
        let mut far = TantivyDocument::new();
        far.add_vector(embedding, &[10.0, 0.0]);
        writer.add_document(far)?;
        writer.commit()?;

        let searcher = index.reader()?.searcher();
        let top = searcher.search(
            &KnnQuery::new(embedding, vec![1.0, 0.0]),
            &TopDocs::with_limit(1).order_by_score(),
        )?;
        assert_eq!(top[0].1.doc_id, 0);
        assert!(top[0].0 < 0.0);
        Ok(())
    }

    #[test]
    fn test_knn_query_dimension_mismatch() -> crate::Result<()> {
        let (index, id, title, embedding) = build_index()?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        add_doc(&mut writer, id, title, embedding, "a", "a", &[1.0, 0.0])?;
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let err = searcher
            .search(
                &KnnQuery::new(embedding, vec![1.0]),
                &TopDocs::with_limit(1).order_by_score(),
            )
            .unwrap_err();
        assert!(
            format!("{err}").contains("dimension"),
            "expected a dimension error, got {err}"
        );
        Ok(())
    }

    #[test]
    fn test_knn_rejects_non_vector_field() -> crate::Result<()> {
        let (index, id, title, embedding) = build_index()?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        add_doc(&mut writer, id, title, embedding, "a", "a", &[1.0, 0.0])?;
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let err = searcher
            .search(
                &KnnQuery::new(title, vec![1.0, 0.0]),
                &TopDocs::with_limit(1).order_by_score(),
            )
            .unwrap_err();
        assert!(
            format!("{err}").contains("not a vector field"),
            "expected a field-type error, got {err}"
        );
        Ok(())
    }

    #[test]
    fn test_knn_two_vector_fields() -> crate::Result<()> {
        let mut schema_builder = Schema::builder();
        let id = schema_builder.add_text_field("id", STRING | STORED);
        let left = schema_builder.add_vector_field("left", 2);
        let right = schema_builder.add_vector_field("right", 2);
        let schema = schema_builder.build();
        let index = Index::builder()
            .schema(schema)
            .with_vector_search()
            .create_in_ram()?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        let mut a = TantivyDocument::new();
        a.add_text(id, "a");
        a.add_vector(left, &[1.0, 0.0]);
        a.add_vector(right, &[0.0, 1.0]);
        writer.add_document(a)?;
        let mut b = TantivyDocument::new();
        b.add_text(id, "b");
        b.add_vector(left, &[0.0, 1.0]);
        b.add_vector(right, &[1.0, 0.0]);
        writer.add_document(b)?;
        writer.commit()?;

        let searcher = index.reader()?.searcher();
        let top_left = searcher.search(
            &KnnQuery::new(left, vec![1.0, 0.0]),
            &TopDocs::with_limit(1).order_by_score(),
        )?;
        let left_doc: TantivyDocument = searcher.doc(top_left[0].1)?;
        assert_eq!(left_doc.get_first(id).and_then(|v| v.as_str()), Some("a"));
        let top_right = searcher.search(
            &KnnQuery::new(right, vec![1.0, 0.0]),
            &TopDocs::with_limit(1).order_by_score(),
        )?;
        let right_doc: TantivyDocument = searcher.doc(top_right[0].1)?;
        assert_eq!(right_doc.get_first(id).and_then(|v| v.as_str()), Some("b"));
        Ok(())
    }

    #[cfg(feature = "mmap")]
    #[test]
    fn test_knn_reopen_from_disk() -> crate::Result<()> {
        let dir = tempfile::TempDir::new().unwrap();
        {
            let index = Index::builder()
                .schema({
                    let mut schema_builder = Schema::builder();
                    schema_builder.add_text_field("id", STRING | STORED);
                    schema_builder.add_vector_field("embedding", 2);
                    schema_builder.build()
                })
                .with_vector_search()
                .create_in_dir(dir.path())?;
            let schema = index.schema();
            let id = schema.get_field("id").unwrap();
            let embedding = schema.get_field("embedding").unwrap();
            let mut writer: IndexWriter = index.writer_for_tests()?;
            let mut doc = TantivyDocument::new();
            doc.add_text(id, "a");
            doc.add_vector(embedding, &[1.0, 0.0]);
            writer.add_document(doc)?;
            writer.commit()?;
        }

        let mut index = Index::open_in_dir(dir.path())?;
        let schema = index.schema();
        let id = schema.get_field("id").unwrap();
        let embedding = schema.get_field("embedding").unwrap();
        let searcher = index.reader()?.searcher();
        let top = searcher.search(
            &KnnQuery::new(embedding, vec![1.0, 0.0]),
            &TopDocs::with_limit(1).order_by_score(),
        )?;
        let doc: TantivyDocument = searcher.doc(top[0].1)?;
        assert_eq!(doc.get_first(id).and_then(|v| v.as_str()), Some("a"));

        index.register_vector_search();
        let mut writer: IndexWriter = index.writer_for_tests()?;
        let mut doc = TantivyDocument::new();
        doc.add_text(id, "b");
        doc.add_vector(embedding, &[0.0, 1.0]);
        writer.add_document(doc)?;
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let top = searcher.search(
            &KnnQuery::new(embedding, vec![0.0, 1.0]),
            &TopDocs::with_limit(1).order_by_score(),
        )?;
        let doc: TantivyDocument = searcher.doc(top[0].1)?;
        assert_eq!(doc.get_first(id).and_then(|v| v.as_str()), Some("b"));
        Ok(())
    }
}
