from src.data.text_fix import repair_mojibake


def test_repairs_double_and_triple_encoding():
    assert repair_mojibake("AlmodÃ³var") == "Almodóvar"
    assert repair_mojibake("Pedro AlmodÃƒÂ³var") == "Pedro Almodóvar"
    assert repair_mojibake("å¥½äºº") == "好人"


def test_leaves_correct_text_alone():
    for s in ["Almodóvar", "cliché", "好人", "plain ascii", "naïve café", "", None]:
        assert repair_mojibake(s) == s
