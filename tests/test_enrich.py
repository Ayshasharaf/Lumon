from lumon.pipeline.enrich import TaskItem, extract_tasks_regex, format_tasks_answer
from lumon.models.schemas import Hit
from lumon.retrieval.query import search_variants


def test_search_variants_adds_keywords():
    variants = search_variants("What tasks does Sarah have?")
    assert len(variants) >= 2
    assert variants[0] == "What tasks does Sarah have?"


def test_extract_tasks_from_bullet():
    hits = [Hit(
        id="1",
        text="- Sarah to prepare the Q3 budget report by March 15\nAssigned to: Sarah",
        source="planning.docx",
    )]
    tasks = extract_tasks_regex(hits)
    assert len(tasks) >= 1
    assert "Sarah" in (tasks[0].assignee or tasks[0].description)


def test_format_tasks_answer():
    text = format_tasks_answer([TaskItem(description="Review contract", assignee="John")])
    assert "Review contract" in text
    assert "John" in text
