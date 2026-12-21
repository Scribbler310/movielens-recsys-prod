"""H1 depends on the masked inputs never containing the title (PREREGISTRATION H1a, H1b)."""

from types import SimpleNamespace

from src.llm.embeddings import make_text
from src.llm.h1_leakage import prompt


def test_embedding_text_full_and_masked():
    full = make_text("Arrival", 2016.0, ["Sci-Fi", "Drama"], ["aliens", "linguistics"], "full")
    masked = make_text("Arrival", 2016.0, ["Sci-Fi", "Drama"], ["aliens", "linguistics"], "masked")
    assert full == "Arrival (2016) | Sci-Fi, Drama | aliens, linguistics"
    assert masked == "2016 | Sci-Fi, Drama | aliens, linguistics"
    assert "Arrival" not in masked


def test_embedding_text_missing_parts():
    assert make_text("X", float("nan"), [], None, "full") == "X | unknown genre"
    assert make_text("X", None, [], None, "masked") == "unknown year | unknown genre"


def test_h1a_masked_prompt_hides_title():
    row = SimpleNamespace(title_clean="Logan", release_year=2017.0, genre_list=["Action", "Sci-Fi"])
    assert "Logan (2017)" in prompt(row, "named")
    m = prompt(row, "masked")
    assert "Logan" not in m and "A 2017 film; genres: Action, Sci-Fi" in m
