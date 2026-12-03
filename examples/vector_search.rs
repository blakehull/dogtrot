// # Vector search example
//
// Index documents with a dense embedding field and retrieve the nearest neighbors
// of a query vector. A lexical filter can restrict the candidate set.

use tantivy::collector::TopDocs;
use tantivy::query::KnnQuery;
use tantivy::schema::{Schema, Value, STORED, TEXT};
use tantivy::vector::VectorOptions;
use tantivy::{Index, IndexWriter, ReloadPolicy, TantivyDocument};

fn main() -> tantivy::Result<()> {
    let mut schema_builder = Schema::builder();
    let title = schema_builder.add_text_field("title", TEXT | STORED);
    let embedding = schema_builder.add_vector_field("embedding", VectorOptions::new(2));
    let schema = schema_builder.build();

    let index = Index::builder()
        .schema(schema)
        .with_vector_search()
        .create_in_ram()?;

    let mut index_writer: IndexWriter = index.writer(50_000_000)?;
    let docs = [
        ("east", [1.0f32, 0.0]),
        ("north", [0.0, 1.0]),
        ("northeast", [0.7, 0.7]),
        ("west", [-1.0, 0.0]),
    ];
    for (name, vector) in docs {
        let mut doc = TantivyDocument::new();
        doc.add_text(title, name);
        doc.add_vector(embedding, &vector);
        index_writer.add_document(doc)?;
    }
    index_writer.commit()?;

    let reader = index
        .reader_builder()
        .reload_policy(ReloadPolicy::Manual)
        .try_into()?;
    let searcher = reader.searcher();

    let query = KnnQuery::new(embedding, vec![0.9, 0.1]);
    let top_docs = searcher.search(&query, &TopDocs::with_limit(2).order_by_score())?;

    for (score, doc_address) in top_docs {
        let retrieved: TantivyDocument = searcher.doc(doc_address)?;
        let name = retrieved.get_first(title).and_then(|value| value.as_str());
        println!("score={score:.4} title={name:?}");
    }

    Ok(())
}
