import psycopg
import pytest

ATTR = (
    "select atttypmod, attgenerated, format_type(atttypid, atttypmod), attnum from pg_attribute "
    "where attrelid = 'chunks'::regclass and attname = %s"
)
INDEX = (
    "select am.amname, oc.opcname from pg_index i "
    "join pg_class c on c.oid = i.indexrelid join pg_am am on am.oid = c.relam "
    "join pg_opclass oc on oc.oid = i.indclass[0] "
    "where i.indrelid = 'chunks'::regclass and i.indkey[0] = %s"
)


@pytest.fixture
def conn(migrated_db_url):
    with psycopg.connect(migrated_db_url, autocommit=True) as c:
        yield c


def _dim(conn) -> int:
    return conn.execute(ATTR, ("embedding",)).fetchone()[0]


def test_extension_and_tables(conn):
    assert conn.execute("select 1 from pg_extension where extname = 'vector'").fetchone()
    for table in ("documents", "chunks"):
        assert conn.execute("select to_regclass(%s)", (table,)).fetchone()[0] is not None


def test_embedding_column_is_fixed_dim_vector(conn):
    typmod, _, typname, _ = conn.execute(ATTR, ("embedding",)).fetchone()
    assert typname.startswith("vector(")
    assert typmod > 0


def test_tsv_is_stored_generated(conn):
    assert conn.execute(ATTR, ("tsv",)).fetchone()[1] == "s"


def test_indexes(conn):
    emb = conn.execute(ATTR, ("embedding",)).fetchone()[3]
    tsv = conn.execute(ATTR, ("tsv",)).fetchone()[3]
    assert any(
        am == "hnsw" and op.endswith("_cosine_ops") for am, op in conn.execute(INDEX, (emb,))
    )
    assert any(am == "gin" for am, _ in conn.execute(INDEX, (tsv,)))


def _vec(dim: int, hot: int) -> str:
    return "[" + ",".join("1" if i == hot else "0" for i in range(dim)) + "]"


def _add_doc(conn, path: str) -> int:
    return conn.execute(
        "insert into documents (source_path, doc_type, title) values (%s, 'policy', 't') "
        "returning id",
        (path,),
    ).fetchone()[0]


def test_round_trip_and_cascade(conn):
    dim = _dim(conn)
    doc = _add_doc(conn, "contract-test/roundtrip")
    try:
        conn.execute(
            "insert into chunks (document_id, ord, text, embedding) values "
            "(%s, 0, 'prior authorization is required for imaging', %s::vector), "
            "(%s, 1, 'office hours are nine to five', %s::vector)",
            (doc, _vec(dim, 0), doc, _vec(dim, 1)),
        )
        nearest = conn.execute(
            "select ord from chunks where document_id = %s "
            "order by embedding <=> %s::vector limit 1",
            (doc, _vec(dim, 1)),
        ).fetchone()[0]
        assert nearest == 1
        hits = conn.execute(
            "select ord from chunks where document_id = %s "
            "and tsv @@ plainto_tsquery('english', 'prior authorization')",
            (doc,),
        ).fetchall()
        assert hits == [(0,)]
        conn.execute("delete from documents where id = %s", (doc,))
        assert conn.execute(
            "select count(*) from chunks where document_id = %s", (doc,)
        ).fetchone()[0] == 0
    finally:
        conn.execute("delete from documents where id = %s", (doc,))
