use std::any::Any;

use common::TerminatingWrite;

use super::codec::{encode_field, write_vector_segment, EncodedField};
use super::hnsw::{build_hnsw_blob, write_hnsw_segment};
use super::reader::VectorReader;
use super::{
    le_bytes_to_f32_vec, vector_fields_in_schema, VectorOptions, HNSW_EXTENSION, VECTOR_EXTENSION,
};
use crate::index::SegmentComponent;
use crate::indexer::doc_id_mapping::DocIdMapping;
use crate::plugin::{PluginMergeContext, PluginWriter, PluginWriterContext, SegmentPlugin};
use crate::schema::document::{ErasedDocument, ErasedValue};
use crate::schema::{Field, Schema};
use crate::{DocId, Segment, TantivyError};

/// Segment plugin that stores dense vector fields in a `.vec` file.
///
/// Register it with [`IndexBuilder::with_vector_search`](crate::IndexBuilder::with_vector_search)
/// or [`IndexBuilder::register_plugin`](crate::IndexBuilder::register_plugin). Re-register after
/// [`Index::open`](crate::Index::open), the same way custom tokenizers are re-attached.
#[derive(Debug, Default, Clone, Copy)]
pub struct VectorPlugin;

impl SegmentPlugin for VectorPlugin {
    fn extensions(&self) -> &[&str] {
        &[VECTOR_EXTENSION, HNSW_EXTENSION]
    }

    fn create_writer(&self, ctx: &PluginWriterContext) -> crate::Result<Box<dyn PluginWriter>> {
        let fields = vector_fields_in_schema(&ctx.segment.schema())?;
        Ok(Box::new(VectorWriter {
            fields,
            rows: Vec::new(),
        }))
    }

    fn merge(&self, ctx: PluginMergeContext) -> crate::Result<()> {
        let field_opts = vector_fields_in_schema(ctx.schema)?;
        let readers: Vec<VectorReader> = ctx
            .readers
            .iter()
            .map(VectorReader::open)
            .collect::<crate::Result<_>>()?;
        let max_doc = ctx.doc_id_mapping.iter_old_doc_addrs().count() as u32;
        let mut encoded = Vec::with_capacity(field_opts.len());
        let mut graphs = Vec::with_capacity(field_opts.len());
        for (field, options) in &field_opts {
            let rows = merge_rows(
                *field,
                &readers,
                ctx.doc_id_mapping.iter_old_doc_addrs(),
                max_doc,
            );
            graphs.push((field.field_id(), build_hnsw_blob(options, &rows)?));
            encoded.push(encode_field(field.field_id(), options, &rows, max_doc));
        }
        write_plugin_files(ctx.target_segment, max_doc, &encoded, &graphs)
    }
}

fn merge_rows(
    field: Field,
    readers: &[VectorReader],
    mapping: impl Iterator<Item = crate::DocAddress>,
    max_doc: u32,
) -> Vec<Option<Vec<f32>>> {
    let mut rows: Vec<Option<Vec<f32>>> = Vec::with_capacity(max_doc as usize);
    for old in mapping {
        let reader = &readers[old.segment_ord as usize];
        let row = reader.column(field).and_then(|column| {
            if !column.has_vector(old.doc_id) {
                return None;
            }
            Some(column.copy_vector(old.doc_id))
        });
        rows.push(row);
    }
    rows
}

struct VectorWriter {
    fields: Vec<(Field, VectorOptions)>,
    rows: Vec<Vec<Option<Vec<f32>>>>,
}

impl VectorWriter {
    fn push_empty_row(&mut self) {
        let nfields = self.fields.len();
        self.rows.push(vec![None; nfields]);
    }
}

impl PluginWriter for VectorWriter {
    fn add_document(
        &mut self,
        doc_id: DocId,
        doc: &dyn ErasedDocument,
        _schema: &Schema,
    ) -> crate::Result<()> {
        while self.rows.len() <= doc_id as usize {
            self.push_empty_row();
        }
        if self.fields.is_empty() {
            return Ok(());
        }
        for (field, value) in doc.erased_fields() {
            let Some(field_idx) = self
                .fields
                .iter()
                .position(|(candidate, _)| *candidate == field)
            else {
                continue;
            };
            let ErasedValue::Leaf(leaf) = value else {
                return Err(TantivyError::InvalidArgument(
                    "vector field values must be a custom byte payload".to_string(),
                ));
            };
            let Some(bytes) = leaf.as_custom() else {
                return Err(TantivyError::InvalidArgument(
                    "vector field values must be a custom byte payload".to_string(),
                ));
            };
            let parsed = le_bytes_to_f32_vec(bytes)?;
            let dim = self.fields[field_idx].1.dim() as usize;
            if parsed.len() != dim {
                return Err(TantivyError::InvalidArgument(format!(
                    "vector field {:?} expected dimension {dim}, got {}",
                    self.fields[field_idx].0,
                    parsed.len()
                )));
            }
            self.rows[doc_id as usize][field_idx] = Some(parsed);
        }
        Ok(())
    }

    fn serialize(
        self: Box<Self>,
        segment: &Segment,
        doc_id_map: Option<&DocIdMapping>,
    ) -> crate::Result<()> {
        let VectorWriter { fields, rows } = *self;
        let max_doc = match doc_id_map {
            Some(mapping) => mapping.len() as u32,
            None => rows.len() as u32,
        };
        let mut encoded = Vec::with_capacity(fields.len());
        let mut graphs = Vec::with_capacity(fields.len());
        for (field_idx, (field, options)) in fields.iter().enumerate() {
            let mut ordered: Vec<Option<Vec<f32>>> = Vec::with_capacity(max_doc as usize);
            if let Some(mapping) = doc_id_map {
                for old in mapping.iter_old_doc_ids() {
                    ordered.push(
                        rows.get(old as usize)
                            .and_then(|row| row.get(field_idx).cloned())
                            .flatten(),
                    );
                }
            } else {
                for row in &rows {
                    ordered.push(row.get(field_idx).cloned().flatten());
                }
            }
            graphs.push((field.field_id(), build_hnsw_blob(options, &ordered)?));
            encoded.push(encode_field(field.field_id(), options, &ordered, max_doc));
        }
        write_plugin_files(segment, max_doc, &encoded, &graphs)
    }

    fn mem_usage(&self) -> usize {
        self.rows
            .iter()
            .flat_map(|row| row.iter())
            .map(|slot| slot.as_ref().map(Vec::len).unwrap_or(0) * 4)
            .sum()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn write_plugin_files(
    segment: &Segment,
    max_doc: u32,
    fields: &[EncodedField],
    graphs: &[(u32, Vec<u8>)],
) -> crate::Result<()> {
    let mut write = segment.open_write(SegmentComponent::Custom(VECTOR_EXTENSION.to_string()))?;
    write_vector_segment(&mut write, max_doc, fields)?;
    TerminatingWrite::terminate(write)?;
    let mut graph = segment.open_write(SegmentComponent::Custom(HNSW_EXTENSION.to_string()))?;
    write_hnsw_segment(&mut graph, graphs)?;
    TerminatingWrite::terminate(graph)?;
    Ok(())
}
