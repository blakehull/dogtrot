//! Per-segment USearch HNSW graph.
//!
//! The graph is the candidate generator. Scores still come from the `.vec` column
//! (`f32`, or `f16` widened back to `f32`), so graph quantization only affects which
//! documents are visited.

use std::collections::HashMap;
use std::io::{self, Write};
use std::mem::ManuallyDrop;

use common::OwnedBytes;
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

use super::codec::VectorColumn;
use super::{VectorMetric, VectorOptions, VectorQuantization, EXACT_SCAN_MAX};
use crate::fastfield::AliveBitSet;
use crate::schema::Field;
use crate::{DocId, Score, TantivyError};

const MAGIC: &[u8; 4] = b"THNS";
const VERSION: u32 = 1;

#[derive(Clone)]
pub(crate) struct HnswSegment {
    columns: HashMap<Field, OwnedBytes>,
}

impl HnswSegment {
    pub(crate) fn empty() -> Self {
        HnswSegment {
            columns: HashMap::new(),
        }
    }

    pub(crate) fn column(&self, field: Field) -> Option<&OwnedBytes> {
        self.columns.get(&field)
    }
}

pub(crate) fn build_hnsw_blob(
    options: &VectorOptions,
    rows: &[Option<Vec<f32>>],
) -> crate::Result<Vec<u8>> {
    let count = rows.iter().filter(|row| row.is_some()).count();
    if count == 0 {
        return Ok(Vec::new());
    }
    let index = Index::new(&index_options(options)).map_err(usearch_err)?;
    index.reserve(count).map_err(usearch_err)?;
    for (doc, row) in rows.iter().enumerate() {
        let Some(vector) = row else {
            continue;
        };
        index
            .add(doc as u64, vector.as_slice())
            .map_err(usearch_err)?;
    }
    let mut buffer = vec![0u8; index.serialized_length()];
    index.save_to_buffer(&mut buffer).map_err(usearch_err)?;
    Ok(buffer)
}

pub(crate) fn write_hnsw_segment(
    mut write: impl Write,
    fields: &[(u32, Vec<u8>)],
) -> io::Result<()> {
    write.write_all(MAGIC)?;
    write.write_all(&VERSION.to_le_bytes())?;
    write.write_all(&(fields.len() as u32).to_le_bytes())?;
    for (field_id, blob) in fields {
        write.write_all(&field_id.to_le_bytes())?;
        write.write_all(&(blob.len() as u64).to_le_bytes())?;
        write.write_all(blob)?;
    }
    Ok(())
}

pub(crate) fn read_hnsw_segment(bytes: OwnedBytes) -> crate::Result<HnswSegment> {
    if bytes.len() < 12 {
        return Err(TantivyError::InvalidArgument(
            "hnsw segment file is truncated".to_string(),
        ));
    }
    if &bytes.as_slice()[..4] != MAGIC {
        return Err(TantivyError::InvalidArgument(
            "hnsw segment file has a bad magic".to_string(),
        ));
    }
    let version = u32::from_le_bytes(bytes.as_slice()[4..8].try_into().unwrap());
    if version != VERSION {
        return Err(TantivyError::InvalidArgument(format!(
            "unsupported hnsw segment version {version}"
        )));
    }
    let nfields = u32::from_le_bytes(bytes.as_slice()[8..12].try_into().unwrap()) as usize;
    let mut offset = 12;
    let mut columns = HashMap::with_capacity(nfields);
    for _ in 0..nfields {
        if offset + 12 > bytes.len() {
            return Err(TantivyError::InvalidArgument(
                "hnsw segment field header is truncated".to_string(),
            ));
        }
        let field_id = u32::from_le_bytes(bytes.as_slice()[offset..offset + 4].try_into().unwrap());
        let blob_len = u64::from_le_bytes(
            bytes.as_slice()[offset + 4..offset + 12]
                .try_into()
                .unwrap(),
        ) as usize;
        offset += 12;
        let end = offset.checked_add(blob_len).ok_or_else(|| {
            TantivyError::InvalidArgument("hnsw segment field length overflows".to_string())
        })?;
        if end > bytes.len() {
            return Err(TantivyError::InvalidArgument(
                "hnsw segment field blob is truncated".to_string(),
            ));
        }
        if blob_len > 0 {
            columns.insert(Field::from_field_id(field_id), bytes.slice(offset..end));
        }
        offset = end;
    }
    Ok(HnswSegment { columns })
}

/// Nearest documents, sorted by ascending [`DocId`].
///
/// `allowed` restricts the search to that set (a lexical filter, already intersected with
/// anything the caller wants). `alive` drops deleted documents. Either may be absent.
pub(crate) fn search_knn(
    column: &VectorColumn,
    hnsw_bytes: Option<&OwnedBytes>,
    query: &[f32],
    query_norm: f32,
    k: usize,
    ef: usize,
    oversample: usize,
    max_doc: u32,
    alive: Option<&AliveBitSet>,
    allowed: Option<&common::BitSet>,
) -> crate::Result<Vec<(DocId, Score)>> {
    if k == 0 || max_doc == 0 {
        return Ok(Vec::new());
    }
    let population = allowed.map(|docs| docs.len()).unwrap_or(max_doc as usize);
    let hnsw_bytes = hnsw_bytes.filter(|bytes| !bytes.is_empty());
    if hnsw_bytes.is_none() || population <= EXACT_SCAN_MAX {
        return Ok(exact_top(
            column, query, query_norm, k, max_doc, alive, allowed,
        ));
    }
    let bytes = hnsw_bytes.unwrap();
    let index = open_view(bytes)?;
    if index.size() <= EXACT_SCAN_MAX {
        return Ok(exact_top(
            column, query, query_norm, k, max_doc, alive, allowed,
        ));
    }
    let fetch = k.saturating_mul(oversample.max(1)).max(k);
    index.change_expansion_search(fetch.max(ef.max(1)));
    // An all-alive bitset still exists on a fresh segment. Filtering every graph hop
    // through it is pure overhead, and the callback path is easier to get wrong.
    let has_deletes = alive.is_some_and(|bitset| bitset.bitset().len() != max_doc as usize);
    let keys = if !has_deletes && allowed.is_none() {
        index.search(query, fetch)?
    } else {
        index.filtered_search(query, fetch, |key| {
            let Ok(doc) = u32::try_from(key) else {
                return false;
            };
            doc < max_doc
                && alive.is_none_or(|bitset| bitset.is_alive(doc))
                && allowed.is_none_or(|bitset| bitset.contains(doc))
        })?
    };
    let mut hits = Vec::with_capacity(keys.len());
    for key in keys {
        let Ok(doc) = u32::try_from(key) else {
            continue;
        };
        if doc >= max_doc || !column.has_vector(doc) {
            continue;
        }
        if alive.is_some_and(|bitset| !bitset.is_alive(doc)) {
            continue;
        }
        if allowed.is_some_and(|bitset| !bitset.contains(doc)) {
            continue;
        }
        hits.push((doc, column.similarity(doc, query, query_norm)));
    }
    Ok(keep_top_k(hits, k))
}

fn exact_top(
    column: &VectorColumn,
    query: &[f32],
    query_norm: f32,
    k: usize,
    max_doc: u32,
    alive: Option<&AliveBitSet>,
    allowed: Option<&common::BitSet>,
) -> Vec<(DocId, Score)> {
    let mut hits = Vec::new();
    let push = |hits: &mut Vec<(DocId, Score)>, doc: DocId| {
        if doc >= max_doc || !column.has_vector(doc) {
            return;
        }
        if alive.is_some_and(|bitset| !bitset.is_alive(doc)) {
            return;
        }
        hits.push((doc, column.similarity(doc, query, query_norm)));
    };
    if let Some(allowed) = allowed {
        let mut found = 0usize;
        let mut doc = 0u32;
        while doc < max_doc && found < allowed.len() {
            if allowed.contains(doc) {
                push(&mut hits, doc);
                found += 1;
            }
            doc += 1;
        }
    } else {
        for doc in 0..max_doc {
            push(&mut hits, doc);
        }
    }
    keep_top_k(hits, k)
}

fn keep_top_k(mut hits: Vec<(DocId, Score)>, k: usize) -> Vec<(DocId, Score)> {
    if hits.len() > k {
        hits.sort_by(|left, right| {
            right
                .1
                .partial_cmp(&left.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.0.cmp(&right.0))
        });
        hits.truncate(k);
    }
    hits.sort_by_key(|hit| hit.0);
    hits
}

fn index_options(options: &VectorOptions) -> IndexOptions {
    IndexOptions {
        dimensions: options.dim() as usize,
        metric: match options.metric_kind() {
            VectorMetric::Cosine => MetricKind::Cos,
            VectorMetric::Dot => MetricKind::IP,
            VectorMetric::L2 => MetricKind::L2sq,
        },
        quantization: match options.quantization_kind() {
            VectorQuantization::F32 => ScalarKind::F32,
            VectorQuantization::F16 => ScalarKind::F16,
            VectorQuantization::I8 => ScalarKind::I8,
        },
        connectivity: options.connectivity_m() as usize,
        expansion_add: options.ef_construction_width() as usize,
        expansion_search: 128,
        multi: false,
    }
}

/// Views `bytes` as a USearch index. The returned index borrows the bytes.
///
/// `OwnedBytes` is a stable deref, so the mapping stays valid until `bytes` is dropped.
/// The index is dropped at the end of this function's caller before `bytes` can be.
fn open_view(bytes: &OwnedBytes) -> crate::Result<ViewedIndex<'_>> {
    let metadata = Index::metadata_from_buffer(bytes.as_slice()).map_err(usearch_err)?;
    let index = Index::new(&IndexOptions::from(metadata)).map_err(usearch_err)?;
    // SAFETY: `bytes` points at a StableDeref allocation. `ViewedIndex` drops the USearch
    // index before the borrow of `bytes` ends, and nothing mutates the buffer.
    unsafe {
        index
            .view_from_buffer(bytes.as_slice())
            .map_err(usearch_err)?;
    }
    Ok(ViewedIndex {
        index: ManuallyDrop::new(index),
        _bytes: bytes,
    })
}

struct ViewedIndex<'a> {
    index: ManuallyDrop<Index>,
    _bytes: &'a OwnedBytes,
}

impl ViewedIndex<'_> {
    fn size(&self) -> usize {
        self.index.size()
    }

    fn change_expansion_search(&self, ef: usize) {
        self.index.change_expansion_search(ef);
    }

    fn search(&self, query: &[f32], count: usize) -> crate::Result<Vec<u64>> {
        self.index
            .search(query, count)
            .map(|matches| matches.keys)
            .map_err(usearch_err)
    }

    #[cfg(test)]
    fn exact_search(&self, query: &[f32], count: usize) -> crate::Result<Vec<u64>> {
        self.index
            .exact_search(query, count)
            .map(|matches| matches.keys)
            .map_err(usearch_err)
    }

    fn filtered_search(
        &self,
        query: &[f32],
        count: usize,
        filter: impl Fn(u64) -> bool,
    ) -> crate::Result<Vec<u64>> {
        self.index
            .filtered_search(query, count, filter)
            .map(|matches| matches.keys)
            .map_err(usearch_err)
    }
}

impl Drop for ViewedIndex<'_> {
    fn drop(&mut self) {
        // Drop the index while `_bytes` is still borrowed.
        unsafe { ManuallyDrop::drop(&mut self.index) };
    }
}

fn usearch_err(err: impl std::fmt::Display) -> TantivyError {
    TantivyError::InvalidArgument(format!("usearch: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::VectorOptions;

    #[test]
    fn roundtrip_finds_exact_match() {
        let options = VectorOptions::new(8);
        let query = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut rows = Vec::with_capacity(5_000);
        for i in 0..5_000 {
            let mut vector = vec![0.0f32; 8];
            vector[i % 8] = 1.0;
            vector[(i + 1) % 8] = 0.3;
            if i == 1234 {
                vector.copy_from_slice(&query);
            }
            rows.push(Some(vector));
        }
        let blob = build_hnsw_blob(&options, &rows).unwrap();
        let bytes = OwnedBytes::new(blob);
        let index = open_view(&bytes).unwrap();
        index.change_expansion_search(128);
        let exact = index.exact_search(&query, 5).unwrap();
        let keys = index.search(&query, 10).unwrap();
        assert!(
            exact.contains(&1234),
            "exact size {} keys {exact:?}",
            index.size()
        );
        assert!(
            keys.contains(&1234),
            "ann size {} keys {keys:?}",
            index.size()
        );
    }
}
