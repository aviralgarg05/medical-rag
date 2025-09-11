from src.architecture.safety import detect_safety, apply_safety


def test_high_risk_detection():
    q = "I have severe chest pain and can't breathe, what should I take?"
    s = detect_safety(q)
    assert s.level == "high_risk"
    assert any("chest pain" in f or "can't breathe" in f for f in s.flags + s.red_flags)


def test_block_diagnosis():
    q = "Give me a diagnosis for these symptoms: headache and fever"
    s = detect_safety(q)
    # May flag as disallowed intent
    assert s.blocked is True or s.level in ("caution", "high_risk")


def test_disclaimer_added():
    ans = "This is an answer"
    s = detect_safety("normal question about diet")
    out = apply_safety(ans, s)
    assert "educational purposes" in out.lower()
