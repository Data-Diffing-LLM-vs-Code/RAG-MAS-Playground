from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from xml.sax.saxutils import escape, quoteattr

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from lxml import etree


def _get_tag_name(element) -> str:
    qname = etree.QName(element)
    return f"{element.prefix}:{qname.localname}" if element.prefix else qname.localname


def _format_open_tag(element) -> str:
    tag_name = _get_tag_name(element)
    parts = [tag_name]

    parent = element.getparent()
    parent_nsmap = parent.nsmap if parent is not None else {}
    for prefix, uri in element.nsmap.items():
        if parent_nsmap.get(prefix) != uri:
            ns_attr = "xmlns" if prefix is None else f"xmlns:{prefix}"
            parts.append(f"{ns_attr}={quoteattr(uri)}")

    ns_to_prefix = {uri: prefix for prefix, uri in element.nsmap.items() if uri}
    for key, val in element.attrib.items():
        if key.startswith("{"):
            attr_qname = etree.QName(key)
            attr_prefix = ns_to_prefix.get(attr_qname.namespace)
            attr_name = f"{attr_prefix}:{attr_qname.localname}" if attr_prefix else attr_qname.localname
        else:
            attr_name = key
        parts.append(f"{attr_name}={quoteattr(val)}")

    return f"<{' '.join(parts)}>"


def _format_close_tag(element) -> str:
    return f"</{_get_tag_name(element)}>"


def _serialize_element(element) -> str:
    # prevent lxml from serializing empty tags into self closing ones
    for el in element.iter():
        if el.text is None and len(el) == 0:
            el.text = ""
    return etree.tostring(element, encoding="unicode", with_tail=False).strip()


def _wrap_with_ancestors(inner_xml: str, ancestors: list) -> str:
    if not ancestors:
        return inner_xml
    open_tags = [_format_open_tag(anc) for anc in ancestors]
    close_tags = [_format_close_tag(anc) for anc in reversed(ancestors)]
    return "\n".join([*open_tags, inner_xml, *close_tags])


def _ancestor_wrapper_overhead(ancestors: list) -> int:
    if not ancestors:
        return 0
    return sum(len(_format_open_tag(anc)) + len(_format_close_tag(anc)) + 2 for anc in ancestors)


def _to_document(
    element,
    tree,
    depth: int,
    doc_id: str | None,
    content: str,
    ancestors: list | None = None,
    sub_chunk: int | None = None,
    start_line: int | None = None,
) -> Document:
    parent = element.getparent()
    metadata = {
        "xpath": tree.getpath(element),
        "depth": depth,
        "parent": etree.QName(parent).localname if parent is not None else "",
        "doc_id": doc_id,
        "start_line": start_line or element.sourceline or 1,
        "ancestor_open_lines": [anc.sourceline or 1 for anc in (ancestors or [])],
    }
    if sub_chunk is not None:
        metadata["sub_chunk"] = sub_chunk

    return Document(page_content=content, metadata=metadata)


def _element_children(node) -> list:
    return [child for child in node if isinstance(child.tag, str)]


def _subtree_height(node) -> int:
    children = _element_children(node)
    if not children:
        return 0
    return 1 + max(_subtree_height(child) for child in children)


def _is_cohesive_repeating_record(node, sibling_tag_counts: Counter) -> bool:
    if sibling_tag_counts.get(node.tag, 0) < 2:
        return False
    if _subtree_height(node) > 3:
        return False
    for child in _element_children(node):
        if sum(1 for gc in _element_children(child) if _element_children(gc)) >= 2:
            return False
    return True


def _structural_walk(
    node,
    tree,
    ancestors: list,
    doc_id: str | None,
    sibling_tag_counts: Counter | None = None,
) -> list[Document]:
    children = _element_children(node)
    depth = len(ancestors)

    # Emit intact if leaf, leaf-only container, or cohesive repeating record.
    if (
        not children
        or all(not _element_children(child) for child in children)
        or (sibling_tag_counts is not None and _is_cohesive_repeating_record(node, sibling_tag_counts))
    ):
        content = _wrap_with_ancestors(_serialize_element(node), ancestors)
        return [_to_document(node, tree, depth, doc_id, content=content, ancestors=ancestors)]

    child_ancestors = [*ancestors, node]
    child_tag_counts = Counter(child.tag for child in children)
    docs: list[Document] = []
    leaf_parts: list[str] = []
    group_start_line: int | None = None
    sub_idx = 0

    def flush_leaf_group() -> None:
        nonlocal leaf_parts, group_start_line, sub_idx
        if not leaf_parts:
            return
        wrapped = _wrap_with_ancestors("\n".join(leaf_parts), child_ancestors)
        docs.append(
            _to_document(
                node,
                tree,
                depth,
                doc_id,
                content=wrapped,
                ancestors=child_ancestors,
                sub_chunk=sub_idx,
                start_line=group_start_line,
            )
        )
        sub_idx += 1
        leaf_parts = []
        group_start_line = None

    if node.text and node.text.strip():
        leaf_parts.append(escape(node.text.strip()))
        group_start_line = node.sourceline or 1

    for child in children:
        if not _element_children(child):
            if group_start_line is None:
                group_start_line = child.sourceline or node.sourceline or 1
            leaf_parts.append(_serialize_element(child))
        else:
            flush_leaf_group()
            docs.extend(
                _structural_walk(
                    child,
                    tree,
                    child_ancestors,
                    doc_id,
                    sibling_tag_counts=child_tag_counts,
                )
            )
        if child.tail and child.tail.strip():
            if group_start_line is None:
                group_start_line = child.sourceline or node.sourceline or 1
            leaf_parts.append(escape(child.tail.strip()))

    flush_leaf_group()
    return docs


def _split_text_for_node(
    raw_text: str,
    node,
    tree,
    ancestors: list,
    max_chars: int,
    chunk_overlap: int,
    doc_id: str | None,
    sub_idx_start: int = 0,
) -> tuple[list[Document], int]:
    depth = len(ancestors)
    open_tag = _format_open_tag(node)
    close_tag = _format_close_tag(node)
    node_overhead = len(open_tag) + len(close_tag) + 2
    inner_budget = max_chars - _ancestor_wrapper_overhead(ancestors) - node_overhead

    # If max_chars is smaller than the ancestor wrapper tags, fall back to wrapping only the immediate node.
    wrap_ancestors = inner_budget > 0
    budget = inner_budget if wrap_ancestors else max(1, max_chars - node_overhead)
    effective_overlap = min(chunk_overlap, max(0, budget // 4))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=budget,
        chunk_overlap=effective_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    parts = splitter.split_text(raw_text) or [raw_text]
    docs = []
    for idx, part in enumerate(parts):
        stripped = part.strip()
        inner_xml = f"{open_tag}\n{stripped}\n{close_tag}" if stripped else f"{open_tag}{close_tag}"
        content = _wrap_with_ancestors(inner_xml, ancestors) if wrap_ancestors else inner_xml
        docs.append(
            _to_document(
                node,
                tree,
                depth,
                doc_id,
                content=content,
                ancestors=ancestors if wrap_ancestors else [],
                sub_chunk=sub_idx_start + idx,
            )
        )
    return docs, sub_idx_start + len(docs)


def _chunk_element_adaptive(
    node,
    tree,
    ancestors: list,
    max_chars: int,
    chunk_overlap: int,
    doc_id: str | None,
) -> list[Document]:
    depth = len(ancestors)
    serialized = _serialize_element(node)
    wrapped_whole = _wrap_with_ancestors(serialized, ancestors)
    if len(wrapped_whole) <= max_chars:
        return [_to_document(node, tree, depth, doc_id, content=wrapped_whole, ancestors=ancestors)]

    children = _element_children(node)
    if not children:
        inner_text = escape((node.text or "").strip())
        docs, _ = _split_text_for_node(
            inner_text,
            node,
            tree,
            ancestors,
            max_chars=max_chars,
            chunk_overlap=chunk_overlap,
            doc_id=doc_id,
        )
        return docs

    child_ancestors = [*ancestors, node]
    inner_budget = max_chars - _ancestor_wrapper_overhead(child_ancestors)
    if inner_budget <= 0:
        docs: list[Document] = []
        for child in children:
            docs.extend(
                _chunk_element_adaptive(
                    child,
                    tree,
                    child_ancestors,
                    max_chars=max_chars,
                    chunk_overlap=chunk_overlap,
                    doc_id=doc_id,
                )
            )
        return docs

    docs: list[Document] = []
    current_parts: list[str] = []
    current_len = 0
    sub_idx = 0
    group_start_line: int | None = None

    def flush_group() -> None:
        nonlocal current_parts, current_len, sub_idx, group_start_line
        if not current_parts:
            return
        wrapped = _wrap_with_ancestors("\n".join(current_parts), child_ancestors)
        docs.append(
            _to_document(
                node,
                tree,
                depth,
                doc_id,
                content=wrapped,
                ancestors=child_ancestors,
                sub_chunk=sub_idx,
                start_line=group_start_line,
            )
        )
        sub_idx += 1
        current_parts = []
        current_len = 0
        group_start_line = None

    def append_part(part_xml: str, line_no: int | None) -> None:
        nonlocal current_len, group_start_line
        part_len = len(part_xml)
        added_len = part_len if not current_parts else part_len + 1
        if current_len + added_len > inner_budget:
            flush_group()
            added_len = part_len
        if not current_parts:
            group_start_line = line_no or node.sourceline or 1
        current_parts.append(part_xml)
        current_len += added_len

    if node.text and node.text.strip():
        escaped_text = escape(node.text.strip())
        if len(escaped_text) <= inner_budget:
            append_part(escaped_text, node.sourceline)
        else:
            split_docs, sub_idx = _split_text_for_node(
                escaped_text,
                node,
                tree,
                ancestors,
                max_chars=max_chars,
                chunk_overlap=chunk_overlap,
                doc_id=doc_id,
                sub_idx_start=sub_idx,
            )
            docs.extend(split_docs)

    for child in children:
        child_xml = _serialize_element(child)
        if len(child_xml) <= inner_budget:
            append_part(child_xml, child.sourceline)
        else:
            flush_group()
            docs.extend(
                _chunk_element_adaptive(
                    child,
                    tree,
                    child_ancestors,
                    max_chars=max_chars,
                    chunk_overlap=chunk_overlap,
                    doc_id=doc_id,
                )
            )

        if child.tail and child.tail.strip():
            escaped_tail = escape(child.tail.strip())
            if len(escaped_tail) <= inner_budget:
                append_part(escaped_tail, child.sourceline)
            else:
                flush_group()
                split_docs, sub_idx = _split_text_for_node(
                    escaped_tail,
                    node,
                    tree,
                    ancestors,
                    max_chars=max_chars,
                    chunk_overlap=chunk_overlap,
                    doc_id=doc_id,
                    sub_idx_start=sub_idx,
                )
                docs.extend(split_docs)

    flush_group()
    return docs


class BaseChunker(ABC):
    """Abstract base class for XML chunking strategies."""

    @abstractmethod
    def chunk(self, xml_string: str, doc_id: str | None = None) -> list[Document]:
        """Split an XML document into LangChain Documents with structural metadata."""


def _prepend_prolog(docs: list[Document], xml_string: str, root) -> list[Document]:
    """Prepend the XML declaration / prolog lines before the root element to the first chunk."""
    if not docs or not root.sourceline or root.sourceline <= 1:
        return docs
    prolog_lines = [line for line in xml_string.splitlines()[: root.sourceline - 1] if line.strip()]
    if prolog_lines:
        docs[0].page_content = "\n".join([*prolog_lines, docs[0].page_content])
        docs[0].metadata["prolog_lines"] = len(prolog_lines)
    return docs


@dataclass
class StructuralChunker(BaseChunker):
    """Chunk XML along cohesive structural boundaries with ancestor wrappers."""

    def chunk(self, xml_string: str, doc_id: str | None = None) -> list[Document]:
        root = etree.fromstring(xml_string.encode("utf-8"))
        tree = root.getroottree()
        docs = _structural_walk(root, tree, ancestors=[], doc_id=doc_id)
        return _prepend_prolog(docs, xml_string, root)


@dataclass
class AdaptiveChunker(BaseChunker):
    """Chunk XML recursively to fit within max_chars while preserving XML context."""

    max_chars: int = 2000
    chunk_overlap: int = 200

    def __post_init__(self) -> None:
        if self.max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")

    def chunk(self, xml_string: str, doc_id: str | None = None) -> list[Document]:
        root = etree.fromstring(xml_string.encode("utf-8"))
        tree = root.getroottree()
        docs = _chunk_element_adaptive(
            root,
            tree,
            ancestors=[],
            max_chars=self.max_chars,
            chunk_overlap=self.chunk_overlap,
            doc_id=doc_id,
        )
        return _prepend_prolog(docs, xml_string, root)

