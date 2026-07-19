from lumon.chat.router import classify, route, Intent


def test_classify_tasks():
    assert classify("What tasks are in my documents?") == Intent.TASKS
    assert classify("Who is assigned to the Q3 report?") == Intent.TASKS


def test_classify_qa_for_people_questions():
    assert classify("Who is mentioned in the budget doc?") == Intent.QA
    assert classify("What is the revenue forecast?") == Intent.QA
    assert classify("What does it say about refund validation?") == Intent.QA
    assert classify("What do the documents say about auth tokens?") == Intent.QA
    assert classify("How does double-entry validation handle partial refunds?") == Intent.QA


def test_classify_summarize_only_when_explicit():
    assert classify("Summarize the budget report") == Intent.SUMMARIZE
    assert classify("Give me a summary of Q3") == Intent.SUMMARIZE
    assert classify("summary of onboarding") == Intent.SUMMARIZE
    assert classify("Explain how refunds work") == Intent.QA


def test_route_structured_for_tasks():
    plan = route("List action items")
    assert plan.mode.value == "structured"
    assert plan.intent == Intent.TASKS
