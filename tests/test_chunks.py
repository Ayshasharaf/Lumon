from llama_index.core.schema import TextNode

from lumon.ingest.chunks import resolve_chunk_index
from lumon.models.schemas import Hit, text_id


def _node(node_id: str, text: str, rel_path: str, parent_id: str = "p1") -> TextNode:
    return TextNode(
        text=text,
        id_=node_id,
        metadata={"rel_path": rel_path, "parent_id": parent_id, "source": rel_path.split("/")[-1]},
    )


class _FakeIndex:
    def __init__(self, nodes):
        self.docstore = type("DS", (), {"docs": {n.node_id: n for n in nodes}})()


def test_resolve_chunk_index_matches_document_order():
    nodes = [
        _node("n1", "first chunk about alpha", "Meeting_23_Aug.docx"),
        _node("n2", "second chunk meet up point here", "Meeting_23_Aug.docx"),
        _node("n3", "third chunk other file", "Other.docx"),
    ]
    index = _FakeIndex(nodes)
    hit = Hit(
        id=text_id("second chunk meet up point here"),
        text="second chunk meet up point here",
        parent_id="p1",
        source="Meeting_23_Aug.docx",
        metadata={"rel_path": "Meeting_23_Aug.docx", "node": nodes[1]},
    )
    assert resolve_chunk_index(index, hit) == 2
