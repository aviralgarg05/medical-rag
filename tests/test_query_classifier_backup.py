from src.architecture.query_classifier import classify_and_expand


def test_symptom_intent():
    qa = classify_and_expand("What are the early symptoms of diabetes?")
    assert "symptoms" in qa.intents or "general_info" in qa.intents
    assert any("diabetes" in e for e in qa.expansions)


def test_general_info_default():
    qa = classify_and_expand("Tell me about hydration")
    assert "general_info" in qa.intents
