```aiignore
     _             __ _    _                       _    
  __| |    ___    / _` |  | |_      _ _    ___    | |_  
 / _` |   / _ \   \__, |  |  _|    | '_|  / _ \   |  _| 
 \__,_|   \___/   |___/   _\__|   _|_|_   \___/   _\__| 
_|"""""|_|"""""|_|"""""|_|"""""|_|"""""|_|"""""|_|"""""|
"`-0-0-'"`-0-0-'"`-0-0-'"`-0-0-'"`-0-0-'"`-0-0-'"`-0-0-'
```

Dogtrot is a fork of tantivy that does vector search.

The crate is still `tantivy`. Each segment keeps the original vectors in a `.vec` file and a [USearch] HNSW graph in a `.hnsw` file. The column is the rescore and merge source. It is `f32` by default, or `f16` if you set that storage type, and that width is separate from the graph. The graph is int8 by default so a large collection stays memory-mappable. Search walks the graph, then rescores those candidates against the column. Segments of a few thousand documents, and a lexical filter that narrows the set that far, are scored from the column directly.

```rust
use tantivy::collector::TopDocs;
use tantivy::query::KnnQuery;
use tantivy::schema::{Schema, STORED, TEXT};
use tantivy::vector::{VectorMetric, VectorOptions, VectorQuantization, VectorStorage};
use tantivy::{Index, IndexWriter, TantivyDocument};

let mut schema_builder = Schema::builder();
let title = schema_builder.add_text_field("title", TEXT | STORED);
let embedding = schema_builder.add_vector_field(
    "embedding",
    VectorOptions::new(768)
        .metric(VectorMetric::Cosine)          // or Dot, L2
        .storage(VectorStorage::F16)           // .vec column; default is F32
        .quantization(VectorQuantization::I8), // graph; or F16, F32
);
let schema = schema_builder.build();

let index = Index::builder()
    .schema(schema)
    .with_vector_search()
    .create_in_ram()?;

let mut writer: IndexWriter = index.writer(50_000_000)?;
let mut doc = TantivyDocument::new();
doc.add_text(title, "east");
doc.add_vector(embedding, &embedding_768);
writer.add_document(doc)?;
writer.commit()?;

let searcher = index.reader()?.searcher();
let hits = searcher.search(
    &KnnQuery::new(embedding, query_768)
        .with_k(10)    // neighbors returned per segment
        .with_ef(128), // HNSW beam; wider is slower and recalls more
    &TopDocs::with_limit(10).order_by_score(),
)?;
```

`with_k` defaults to 10, `with_ef` to 128, and `with_oversample` to 4 (how many graph hits are exact-rescored for each neighbor kept). `TopDocs` still picks the global top across segments.

Restrict the walk to a lexical match with `KnnQuery::with_filter`. The filter only decides membership. Scores stay vector similarity.

```rust
let hits = searcher.search(
    &KnnQuery::new(embedding, query_768).with_filter(lexical_query),
    &TopDocs::with_limit(10).order_by_score(),
)?;
```

After `Index::open`, call `index.register_vector_search()` before further writes, merges, or garbage collection. Search itself only needs the segment files.

```sh
cargo run --example vector_search
```

[USearch]: https://github.com/unum-cloud/usearch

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