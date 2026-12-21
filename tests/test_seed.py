import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import seed  # noqa: E402

DOC = "The council approved 12 new homes in March 2019. Mayor Ann Lee and Bob Ray of Leeds spoke."


def test_number_changes_value_and_avoids_document_numbers():
    text, info = seed.edit_number("The council approved 12 new homes.", DOC)
    assert info["from"] == "12" and info["to"] not in DOC.split()
    assert text != "The council approved 12 new homes."


def test_number_skips_years():
    assert seed.edit_number("It happened in 2019.", DOC) is None


def test_date_shifts_year_and_month():
    text, info = seed.edit_date("It happened in 2019.", DOC)
    assert info["from"] == "2019" and info["to"] == "2022"
    text, info = seed.edit_date("It happened in March.", DOC)
    assert info["to"] == "June"


def test_negation_inserts_not_once_and_skips_negated():
    text, _ = seed.edit_negation("The plan was approved.")
    assert text == "The plan was not approved."
    assert seed.edit_negation("The plan was not approved.") is None
    assert seed.edit_negation("He cannot go.") is None
    assert seed.edit_negation("They approved it.") is None


def test_edits_are_deterministic_given_seed():
    a = seed.edit_number("Of 12 homes, 3 were sold.", DOC, seed=1)
    b = seed.edit_number("Of 12 homes, 3 were sold.", DOC, seed=1)
    assert a == b


class _Ent:
    def __init__(self, text, label, start):
        self.text, self.label_, self.start_char, self.end_char = text, label, start, start + len(text)


class _Doc:
    def __init__(self, ents):
        self.ents = ents


def _nlp(text):
    ents = []
    for name in ("Ann Lee", "Bob Ray"):
        i = text.find(name)
        if i >= 0:
            ents.append(_Ent(name, "PERSON", i))
    return _Doc(ents)


def test_entity_swap_uses_same_label_entity_from_document():
    text, info = seed.edit_entity("Ann Lee spoke first.", DOC, _nlp, doc_ents=[("Ann Lee", "PERSON"), ("Bob Ray", "PERSON"), ("Leeds", "GPE")])
    assert info["to"] == "Bob Ray" and text == "Bob Ray spoke first."
