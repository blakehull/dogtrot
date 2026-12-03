use common::OwnedBytes;

use super::codec::{read_vector_segment, VectorColumn, VectorSegment};
use super::hnsw::{read_hnsw_segment, HnswSegment};
use super::{HNSW_EXTENSION, VECTOR_EXTENSION};
use crate::directory::error::OpenReadError;
use crate::index::{SegmentComponent, SegmentReader};
use crate::schema::Field;
use crate::TantivyError;

/// Per-segment view of dense vector columns stored by [`super::VectorPlugin`].
#[derive(Clone)]
pub struct VectorReader {
    inner: VectorSegment,
    hnsw: HnswSegment,
}

impl VectorReader {
    /// Opens the `.vec` file of `segment_reader`.
    pub fn open(segment_reader: &SegmentReader) -> crate::Result<Self> {
        let file = segment_reader
            .open_read(SegmentComponent::Custom(VECTOR_EXTENSION.to_string()))
            .map_err(|err| {
                TantivyError::InvalidArgument(format!(
                    "vector segment file is missing ({err}); register VectorPlugin on the index"
                ))
            })?;
        let bytes = file.read_bytes()?;
        let inner = read_vector_segment(bytes)?;
        let hnsw =
            match segment_reader.open_read(SegmentComponent::Custom(HNSW_EXTENSION.to_string())) {
                Ok(file) => read_hnsw_segment(file.read_bytes()?)?,
                Err(OpenReadError::FileDoesNotExist(_)) => HnswSegment::empty(),
                Err(err) => return Err(err.into()),
            };
        Ok(VectorReader { inner, hnsw })
    }

    /// Highest document id in the segment plus one.
    pub fn max_doc(&self) -> u32 {
        self.inner.max_doc()
    }

    /// Column for `field`, if present in this segment.
    pub fn column(&self, field: Field) -> Option<&VectorColumn> {
        self.inner.column(field)
    }

    /// Serialized HNSW graph for `field`, if this segment built one.
    pub(crate) fn hnsw(&self, field: Field) -> Option<&OwnedBytes> {
        self.hnsw.column(field)
    }
}
