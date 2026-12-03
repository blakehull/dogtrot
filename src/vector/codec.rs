//! On-disk layout of the `.vec` segment file.
//!
//! ```text
//! magic:    b"TVEC"
//! version:  u32le = 1
//! max_doc:  u32le
//! nfields:  u32le
//! for each field:
//!     field_id: u32le
//!     dim:      u32le
//!     metric:   u8
//!     pad:      [u8; 3]
//!     presence: ceil(max_doc / 8) bytes
//!     vectors:  max_doc * dim little-endian f32s (zeros if missing)
//! ```

use std::collections::HashMap;
use std::io::{self, Write};

use common::OwnedBytes;

use super::{VectorMetric, VectorOptions};
use crate::schema::Field;
use crate::{DocId, Score, TantivyError};

const MAGIC: &[u8; 4] = b"TVEC";
const VERSION: u32 = 1;

pub(crate) struct EncodedField {
    pub field_id: u32,
    pub dim: u32,
    pub metric: VectorMetric,
    pub presence: Vec<u8>,
    pub vectors: Vec<u8>,
}

pub(crate) fn encode_field(
    field_id: u32,
    options: &VectorOptions,
    rows: &[Option<Vec<f32>>],
    max_doc: u32,
) -> EncodedField {
    let dim = options.dim() as usize;
    let max_doc_usize = max_doc as usize;
    let mut presence = vec![0u8; presence_len(max_doc)];
    let mut vectors = vec![0u8; max_doc_usize * dim * 4];
    for (doc, row) in rows.iter().enumerate().take(max_doc_usize) {
        let Some(values) = row else {
            continue;
        };
        presence[doc / 8] |= 1 << (doc % 8);
        let dest = &mut vectors[doc * dim * 4..];
        for (i, value) in values.iter().enumerate() {
            dest[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    EncodedField {
        field_id,
        dim: options.dim(),
        metric: options.metric_kind(),
        presence,
        vectors,
    }
}

pub(crate) fn write_vector_segment<W: Write>(
    writer: &mut W,
    max_doc: u32,
    fields: &[EncodedField],
) -> io::Result<()> {
    writer.write_all(MAGIC)?;
    writer.write_all(&VERSION.to_le_bytes())?;
    writer.write_all(&max_doc.to_le_bytes())?;
    writer.write_all(&(fields.len() as u32).to_le_bytes())?;
    for field in fields {
        writer.write_all(&field.field_id.to_le_bytes())?;
        writer.write_all(&field.dim.to_le_bytes())?;
        writer.write_all(&[field.metric.to_code(), 0, 0, 0])?;
        writer.write_all(&field.presence)?;
        writer.write_all(&field.vectors)?;
    }
    Ok(())
}

fn presence_len(max_doc: u32) -> usize {
    (max_doc as usize).div_ceil(8)
}

fn read_u32(bytes: &[u8], offset: usize) -> crate::Result<u32> {
    let slice = bytes.get(offset..offset + 4).ok_or_else(|| {
        TantivyError::DataCorruption(crate::error::DataCorruption::comment_only(
            "truncated vector segment header",
        ))
    })?;
    Ok(u32::from_le_bytes(slice.try_into().unwrap()))
}

/// Column of dense vectors for one field in a segment.
#[derive(Clone)]
pub struct VectorColumn {
    dim: u32,
    metric: VectorMetric,
    presence: OwnedBytes,
    vectors: OwnedBytes,
}

impl VectorColumn {
    /// Dimension of each stored vector.
    pub fn dim(&self) -> u32 {
        self.dim
    }

    /// Similarity metric for this column.
    pub fn metric(&self) -> VectorMetric {
        self.metric
    }

    /// Returns true if `doc` has a vector.
    pub fn has_vector(&self, doc: DocId) -> bool {
        let idx = doc as usize;
        let Some(&byte) = self.presence.get(idx / 8) else {
            return false;
        };
        byte & (1 << (idx % 8)) != 0
    }

    /// Similarity of `doc` against `query`.
    ///
    /// `query_norm` is the L2 norm of `query`. For cosine it is used to normalize the document
    /// side; pass 0 if the query is already unit-length and you still want the document
    /// normalized.
    pub fn similarity(&self, doc: DocId, query: &[f32], query_norm: f32) -> Score {
        if !self.has_vector(doc) {
            return 0.0;
        }
        match self.metric {
            VectorMetric::Cosine => cosine(query, query_norm, self.doc_iter(doc)),
            VectorMetric::Dot => dot(query, self.doc_iter(doc)),
            VectorMetric::L2 => neg_squared_l2(query, self.doc_iter(doc)),
        }
    }

    fn doc_iter(&self, doc: DocId) -> DocVectorIter<'_> {
        let dim = self.dim as usize;
        let start = doc as usize * dim * 4;
        DocVectorIter {
            bytes: &self.vectors[start..start + dim * 4],
            offset: 0,
        }
    }

    pub(crate) fn copy_vector(&self, doc: DocId) -> Vec<f32> {
        let dim = self.dim as usize;
        let mut out = Vec::with_capacity(dim);
        let start = doc as usize * dim * 4;
        let bytes = &self.vectors[start..start + dim * 4];
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        out
    }
}

struct DocVectorIter<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl Iterator for DocVectorIter<'_> {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        if self.offset + 4 > self.bytes.len() {
            return None;
        }
        let value =
            f32::from_le_bytes(self.bytes[self.offset..self.offset + 4].try_into().unwrap());
        self.offset += 4;
        Some(value)
    }
}

fn cosine(query: &[f32], query_norm: f32, doc: impl Iterator<Item = f32>) -> Score {
    let mut dot_sum = 0.0f32;
    let mut doc_sq = 0.0f32;
    for (q, d) in query.iter().zip(doc) {
        dot_sum += q * d;
        doc_sq += d * d;
    }
    if query_norm == 0.0 || doc_sq == 0.0 {
        return 0.0;
    }
    dot_sum / (query_norm * doc_sq.sqrt())
}

fn dot(query: &[f32], doc: impl Iterator<Item = f32>) -> Score {
    query.iter().zip(doc).map(|(q, d)| q * d).sum()
}

fn neg_squared_l2(query: &[f32], doc: impl Iterator<Item = f32>) -> Score {
    -query
        .iter()
        .zip(doc)
        .map(|(q, d)| {
            let delta = q - d;
            delta * delta
        })
        .sum::<f32>()
}

/// Parsed `.vec` file for one segment.
#[derive(Clone)]
pub struct VectorSegment {
    max_doc: u32,
    columns: HashMap<Field, VectorColumn>,
}

impl VectorSegment {
    /// Highest document id in the segment plus one.
    pub fn max_doc(&self) -> u32 {
        self.max_doc
    }

    /// Column for `field`, if this segment stored it.
    pub fn column(&self, field: Field) -> Option<&VectorColumn> {
        self.columns.get(&field)
    }
}

pub(crate) fn read_vector_segment(bytes: OwnedBytes) -> crate::Result<VectorSegment> {
    if bytes.len() < 16 {
        return Err(TantivyError::DataCorruption(
            crate::error::DataCorruption::comment_only("vector segment file is too short"),
        ));
    }
    if &bytes[0..4] != MAGIC {
        return Err(TantivyError::DataCorruption(
            crate::error::DataCorruption::comment_only("vector segment magic mismatch"),
        ));
    }
    let version = read_u32(&bytes, 4)?;
    if version != VERSION {
        return Err(TantivyError::DataCorruption(
            crate::error::DataCorruption::comment_only(format!(
                "unsupported vector segment version {version}"
            )),
        ));
    }
    let max_doc = read_u32(&bytes, 8)?;
    let nfields = read_u32(&bytes, 12)? as usize;
    let mut offset = 16usize;
    let mut columns = HashMap::with_capacity(nfields);
    let presence_bytes = presence_len(max_doc);
    for _ in 0..nfields {
        let field_id = read_u32(&bytes, offset)?;
        let dim = read_u32(&bytes, offset + 4)?;
        let metric_code = *bytes.get(offset + 8).ok_or_else(|| {
            TantivyError::DataCorruption(crate::error::DataCorruption::comment_only(
                "truncated vector field header",
            ))
        })?;
        let metric = VectorMetric::from_code(metric_code).ok_or_else(|| {
            TantivyError::DataCorruption(crate::error::DataCorruption::comment_only(format!(
                "unknown vector metric code {metric_code}"
            )))
        })?;
        offset += 12;
        let presence_end = offset + presence_bytes;
        let vectors_len = max_doc as usize * dim as usize * 4;
        let vectors_end = presence_end + vectors_len;
        if vectors_end > bytes.len() {
            return Err(TantivyError::DataCorruption(
                crate::error::DataCorruption::comment_only("truncated vector field payload"),
            ));
        }
        let presence = bytes.slice(offset..presence_end);
        let vectors = bytes.slice(presence_end..vectors_end);
        columns.insert(
            Field::from_field_id(field_id),
            VectorColumn {
                dim,
                metric,
                presence,
                vectors,
            },
        );
        offset = vectors_end;
    }
    Ok(VectorSegment { max_doc, columns })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_codec_roundtrip() {
        let options = VectorOptions::new(2);
        let rows = vec![Some(vec![1.0, 0.0]), None, Some(vec![0.0, 1.0])];
        let encoded = encode_field(7, &options, &rows, 3);
        let mut buf = Vec::new();
        write_vector_segment(&mut buf, 3, &[encoded]).unwrap();
        let segment = read_vector_segment(OwnedBytes::new(buf)).unwrap();
        assert_eq!(segment.max_doc(), 3);
        let column = segment.column(Field::from_field_id(7)).unwrap();
        assert!(column.has_vector(0));
        assert!(!column.has_vector(1));
        assert!(column.has_vector(2));
        let q = [1.0, 0.0];
        let s0 = column.similarity(0, &q, 1.0);
        let s2 = column.similarity(2, &q, 1.0);
        assert!(s0 > s2);
    }

    #[test]
    fn test_empty_segment() {
        let mut buf = Vec::new();
        write_vector_segment(&mut buf, 0, &[]).unwrap();
        let segment = read_vector_segment(OwnedBytes::new(buf)).unwrap();
        assert_eq!(segment.max_doc(), 0);
        assert!(segment.column(Field::from_field_id(0)).is_none());
    }
}
