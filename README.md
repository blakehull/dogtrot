```aiignore
     _             __ _    _                       _    
  __| |    ___    / _` |  | |_      _ _    ___    | |_  
 / _` |   / _ \   \__, |  |  _|    | '_|  / _ \   |  _| 
 \__,_|   \___/   |___/   _\__|   _|_|_   \___/   _\__| 
_|"""""|_|"""""|_|"""""|_|"""""|_|"""""|_|"""""|_|"""""|
"`-0-0-'"`-0-0-'"`-0-0-'"`-0-0-'"`-0-0-'"`-0-0-'"`-0-0-'
```

Dogtrot is a fork of tantivy that does vector search.

The crate is still `tantivy`. Enable the plugin, declare a vector field, and search with `KnnQuery`.

```rust
use tantivy::collector::TopDocs;
use tantivy::query::KnnQuery;
use tantivy::schema::{Schema, STORED, TEXT};
use tantivy::vector::{VectorMetric, VectorOptions};
use tantivy::{Index, IndexWriter, TantivyDocument};

let mut schema_builder = Schema::builder();
let title = schema_builder.add_text_field("title", TEXT | STORED);
let embedding = schema_builder.add_vector_field(
    "embedding",
    VectorOptions::new(2).metric(VectorMetric::Cosine),
);
let schema = schema_builder.build();

let index = Index::builder()
    .schema(schema)
    .with_vector_search()
    .create_in_ram()?;

let mut writer: IndexWriter = index.writer(50_000_000)?;
let mut doc = TantivyDocument::new();
doc.add_text(title, "east");
doc.add_vector(embedding, &[1.0, 0.0]);
writer.add_document(doc)?;
writer.commit()?;

let searcher = index.reader()?.searcher();
let hits = searcher.search(
    &KnnQuery::new(embedding, vec![0.9, 0.1]),
    &TopDocs::with_limit(10).order_by_score(),
)?;
```

Restrict knn to a lexical match with `KnnQuery::with_filter`. Metrics are cosine (default), inner product (`VectorMetric::Dot`), and negative squared L2 (`VectorMetric::L2`). Search is exact over alive documents.

After `Index::open`, call `index.register_vector_search()` before further writes, merges, or garbage collection. Search still works from the on-disk `.vec` file without that.

```sh
cargo run --example vector_search
```

---

All goes back to the earth, \
and so I do not desire\
pride of excess or power,\
but the contentments made\
by men who have had little:\
the fisherman's silence\
receiving the river's grace,\
the gardner's musing on rows.

I lack the peace of simple things.\
I am never wholly in place.\
I find no peace or grace.\
We sell the world to buy fire,\
our way lighted by burning men,\
and that has bent my mind\
and made me think of darkness\
and wish for the dumb life of roots.