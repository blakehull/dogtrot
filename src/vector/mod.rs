//! Dense vector fields and exact k-nearest-neighbor search.
//!
//! Register [`VectorPlugin`](crate::vector::VectorPlugin) on the index, declare a vector field with
//! [`SchemaBuilder::add_vector_field`](crate::schema::SchemaBuilder::add_vector_field), and search
//! with [`KnnQuery`](crate::query::KnnQuery).
//!
//! Each segment stores the original vectors in a `.vec` file and a [USearch] HNSW graph in a
//! `.hnsw` file. The column is `f32` by default, or `f16` via [`VectorStorage`]. The graph is
//! quantized on its own (int8 by default). Search walks the graph, then rescores those candidates
//! against the column. Segments small enough to scan, and selective lexical filters, stay exact.
//!
//! [USearch]: https://github.com/unum-cloud/usearch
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
pub(crate) mod hnsw;
mod plugin;
mod reader;

pub use self::codec::VectorColumn;
pub use self::plugin::VectorPlugin;
pub use self::reader::VectorReader;

use crate::schema::{FieldType, Schema, SchemaBuilder};
use crate::TantivyError;

/// Custom field `type_name` consumed by [`VectorPlugin`].
pub const VECTOR_TYPE_NAME: &str = "vec";

/// Segment file extension written by [`VectorPlugin`] for the exact vectors.
pub const VECTOR_EXTENSION: &str = "vec";

/// Segment file extension written by [`VectorPlugin`] for the HNSW graph.
pub const HNSW_EXTENSION: &str = "hnsw";

/// Below this many accepted documents, knn scores every candidate instead of walking HNSW.
pub(crate) const EXACT_SCAN_MAX: usize = 4_096;

/// Default number of neighbors [`crate::query::KnnQuery`] returns per segment.
pub const DEFAULT_KNN_K: usize = 10;

/// Default HNSW search beam. Wider finds better candidates and costs more.
pub const DEFAULT_HNSW_EF: usize = 128;

/// How many HNSW hits are exact-rescored for each neighbor kept.
pub const DEFAULT_HNSW_OVERSAMPLE: usize = 4;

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

/// Scalar type stored inside the HNSW graph.
///
/// The graph is what gets traversed at query time. The `.vec` column keeps the original vectors
/// at [`VectorStorage`] width and rescores the candidates the graph returns. This setting trades
/// graph memory and recall against build size. [`VectorQuantization::I8`] is the default
/// because a hundred million 768-d vectors do not fit in RAM as `f32`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum VectorQuantization {
    /// Full precision inside the graph.
    F32,
    /// Half precision inside the graph.
    F16,
    /// 8-bit scalar quantization inside the graph.
    #[default]
    I8,
}

impl VectorQuantization {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "f32" => Some(VectorQuantization::F32),
            "f16" => Some(VectorQuantization::F16),
            "i8" => Some(VectorQuantization::I8),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            VectorQuantization::F32 => "f32",
            VectorQuantization::F16 => "f16",
            VectorQuantization::I8 => "i8",
        }
    }
}

/// Scalar type stored in the `.vec` column.
///
/// That column is the rescore and merge source. It is separate from [`VectorQuantization`],
/// which is the type inside the HNSW graph. [`TantivyDocument::add_vector`](crate::TantivyDocument::add_vector)
/// still takes `f32`; the field narrows values when it writes the segment.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum VectorStorage {
    /// 32-bit float.
    #[default]
    F32,
    /// 16-bit float. Half the bytes of [`F32`](Self::F32).
    ///
    /// Components outside about ±65504 become infinity.
    F16,
}

impl VectorStorage {
    pub(crate) fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(VectorStorage::F32),
            1 => Some(VectorStorage::F16),
            _ => None,
        }
    }

    pub(crate) fn to_code(self) -> u8 {
        match self {
            VectorStorage::F32 => 0,
            VectorStorage::F16 => 1,
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        match name {
            "f32" => Some(VectorStorage::F32),
            "f16" => Some(VectorStorage::F16),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            VectorStorage::F32 => "f32",
            VectorStorage::F16 => "f16",
        }
    }

    pub(crate) fn width(self) -> usize {
        match self {
            VectorStorage::F32 => 4,
            VectorStorage::F16 => 2,
        }
    }
}

/// Options for a dense vector field.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorOptions {
    dim: u32,
    metric: VectorMetric,
    storage: VectorStorage,
    quantization: VectorQuantization,
    connectivity: u32,
    ef_construction: u32,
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
            storage: VectorStorage::F32,
            quantization: VectorQuantization::I8,
            connectivity: 16,
            ef_construction: 128,
        }
    }

    /// Sets the similarity metric.
    #[must_use]
    pub fn metric(mut self, metric: VectorMetric) -> Self {
        self.metric = metric;
        self
    }

    /// Sets the scalar type stored in the `.vec` column.
    ///
    /// This is the rescore and merge source. [`VectorStorage::F32`] is the default.
    /// [`VectorStorage::F16`] stores half as many bytes. The HNSW graph uses
    /// [`quantization`](Self::quantization) instead.
    #[must_use]
    pub fn storage(mut self, storage: VectorStorage) -> Self {
        self.storage = storage;
        self
    }

    /// Sets the scalar type stored in the HNSW graph.
    ///
    /// The `.vec` column keeps its own [`VectorStorage`] width for rescoring.
    /// [`VectorQuantization::I8`] is the default graph type.
    #[must_use]
    pub fn quantization(mut self, quantization: VectorQuantization) -> Self {
        self.quantization = quantization;
        self
    }

    /// Sets HNSW connectivity (`M`), the number of neighbors linked to each node.
    ///
    /// # Panics
    ///
    /// Panics if `connectivity` is 0.
    #[must_use]
    pub fn connectivity(mut self, connectivity: u32) -> Self {
        assert!(connectivity > 0, "hnsw connectivity must be greater than 0");
        self.connectivity = connectivity;
        self
    }

    /// Sets HNSW `ef_construction`, the beam width used while inserting vectors.
    ///
    /// # Panics
    ///
    /// Panics if `ef_construction` is 0.
    #[must_use]
    pub fn ef_construction(mut self, ef_construction: u32) -> Self {
        assert!(
            ef_construction > 0,
            "hnsw ef_construction must be greater than 0"
        );
        self.ef_construction = ef_construction;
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

    /// Scalar type of the `.vec` column.
    pub fn storage_kind(&self) -> VectorStorage {
        self.storage
    }

    /// Scalar quantization of the HNSW graph.
    pub fn quantization_kind(&self) -> VectorQuantization {
        self.quantization
    }

    /// HNSW connectivity (`M`).
    pub fn connectivity_m(&self) -> u32 {
        self.connectivity
    }

    /// HNSW construction beam width.
    pub fn ef_construction_width(&self) -> u32 {
        self.ef_construction
    }

    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "dim": self.dim,
            "metric": self.metric.as_str(),
            "storage": self.storage.as_str(),
            "quantization": self.quantization.as_str(),
            "connectivity": self.connectivity,
            "ef_construction": self.ef_construction,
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
        let storage = match params.get("storage") {
            None => VectorStorage::F32,
            Some(value) => {
                let name = value.as_str().ok_or_else(|| {
                    TantivyError::InvalidArgument(
                        "vector field `storage` must be a string".to_string(),
                    )
                })?;
                VectorStorage::from_name(name).ok_or_else(|| {
                    TantivyError::InvalidArgument(format!(
                        "unknown vector storage `{name}`, expected f32 or f16"
                    ))
                })?
            }
        };
        let quantization = match params.get("quantization") {
            None => VectorQuantization::I8,
            Some(value) => {
                let name = value.as_str().ok_or_else(|| {
                    TantivyError::InvalidArgument(
                        "vector field `quantization` must be a string".to_string(),
                    )
                })?;
                VectorQuantization::from_name(name).ok_or_else(|| {
                    TantivyError::InvalidArgument(format!(
                        "unknown vector quantization `{name}`, expected f32, f16, or i8"
                    ))
                })?
            }
        };
        let connectivity = json_u32(params, "connectivity", 16)?;
        let ef_construction = json_u32(params, "ef_construction", 128)?;
        if connectivity == 0 || ef_construction == 0 {
            return Err(TantivyError::InvalidArgument(
                "hnsw connectivity and ef_construction must be greater than 0".to_string(),
            ));
        }
        Ok(VectorOptions {
            dim: dim as u32,
            metric,
            storage,
            quantization,
            connectivity,
            ef_construction,
        })
    }
}

fn json_u32(params: &serde_json::Value, key: &str, default: u32) -> crate::Result<u32> {
    match params.get(key) {
        None => Ok(default),
        Some(value) => {
            let parsed = value.as_u64().ok_or_else(|| {
                TantivyError::InvalidArgument(format!("vector field `{key}` must be an integer"))
            })?;
            u32::try_from(parsed).map_err(|_| {
                TantivyError::InvalidArgument(format!("vector field `{key}` is out of range"))
            })
        }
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
    /// The slice is stored on the document as little-endian `f32` bytes. At commit, the segment
    /// column uses the field's [`VectorStorage`] (`f32` or `f16`). [`VectorPlugin`] checks the
    /// length against the field's configured dimension at index time.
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
        let options = VectorOptions::new(768)
            .metric(VectorMetric::L2)
            .storage(VectorStorage::F16);
        let parsed = VectorOptions::from_params(&options.to_json()).unwrap();
        assert_eq!(parsed, options);

        let mut json = options.to_json();
        json.as_object_mut().unwrap().remove("storage");
        let parsed = VectorOptions::from_params(&json).unwrap();
        assert_eq!(parsed.storage_kind(), VectorStorage::F32);
    }

    #[test]
    fn test_knn_f16_storage() -> crate::Result<()> {
        let mut schema_builder = Schema::builder();
        let embedding = schema_builder.add_vector_field(
            "embedding",
            VectorOptions::new(2).storage(VectorStorage::F16),
        );
        let schema = schema_builder.build();
        let index = Index::builder()
            .schema(schema)
            .with_vector_search()
            .create_in_ram()?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        let mut near = TantivyDocument::new();
        near.add_vector(embedding, &[1.0, 0.0]);
        writer.add_document(near)?;
        let mut far = TantivyDocument::new();
        far.add_vector(embedding, &[0.0, 1.0]);
        writer.add_document(far)?;
        writer.commit()?;

        let searcher = index.reader()?.searcher();
        let top = searcher.search(
            &KnnQuery::new(embedding, vec![1.0, 0.0]),
            &TopDocs::with_limit(1).order_by_score(),
        )?;
        assert_eq!(top[0].1.doc_id, 0);
        assert!(top[0].0 > 0.99);
        Ok(())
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

    #[test]
    fn test_hnsw_finds_planted_neighbor() -> crate::Result<()> {
        // Past EXACT_SCAN_MAX so this walks the USearch graph instead of scoring everyone.
        let n = crate::vector::EXACT_SCAN_MAX + 64;
        let mut schema_builder = Schema::builder();
        let id = schema_builder.add_text_field("id", STRING | STORED);
        let embedding = schema_builder.add_vector_field("embedding", 8);
        let schema = schema_builder.build();
        let index = Index::builder()
            .schema(schema)
            .with_vector_search()
            .create_in_ram()?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        let query = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        for doc_id in 0..n {
            let mut vector = vec![0.0f32; 8];
            vector[doc_id % 8] = 1.0;
            vector[(doc_id + 1) % 8] = 0.3;
            if doc_id == 1234 {
                vector.copy_from_slice(&query);
            }
            let mut doc = TantivyDocument::new();
            doc.add_text(id, if doc_id == 1234 { "planted" } else { "other" });
            doc.add_vector(embedding, &vector);
            writer.add_document(doc)?;
        }
        writer.commit()?;

        let searcher = index.reader()?.searcher();
        let top = searcher.search(
            &KnnQuery::new(embedding, query.to_vec()).with_k(5),
            &TopDocs::with_limit(1).order_by_score(),
        )?;
        let doc: TantivyDocument = searcher.doc(top[0].1)?;
        assert_eq!(
            doc.get_first(id).and_then(|value| value.as_str()),
            Some("planted"),
            "score {}",
            top[0].0
        );
        assert!(top[0].0 > 0.99, "score {}", top[0].0);
        Ok(())
    }
}
