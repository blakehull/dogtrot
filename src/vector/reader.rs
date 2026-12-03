use super::codec::{read_vector_segment, VectorColumn, VectorSegment};
use super::VECTOR_EXTENSION;
use crate::index::{SegmentComponent, SegmentReader};
use crate::schema::Field;
use crate::TantivyError;

/// Per-segment view of dense vector columns stored by [`super::VectorPlugin`].
#[derive(Clone)]
pub struct VectorReader {
    inner: VectorSegment,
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
        Ok(VectorReader { inner })
    }

    /// Highest document id in the segment plus one.
    pub fn max_doc(&self) -> u32 {
        self.inner.max_doc()
    }

    /// Column for `field`, if present in this segment.
    pub fn column(&self, field: Field) -> Option<&VectorColumn> {
        self.inner.column(field)
    }
}
