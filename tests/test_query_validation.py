from src.query_validation import is_medical_query


def test_rejects_non_medical_question():
    assert not is_medical_query("What are you doing?")


def test_accepts_medical_questions_with_common_terms():
    assert is_medical_query("What symptoms can pneumonia cause?")
    assert is_medical_query("Can this medication affect blood pressure?")
