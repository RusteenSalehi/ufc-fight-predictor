"""The possible-veteran check (D78): candidates only, never a link."""

import pytest

from ufc.predict.veterans import load_dismissals, possible_veterans

DATASET = {
    "d" * 16: ("Diego Ferreira", {"Lightweight"}),
    "c" * 16: ("Cezar Ferreira", {"Middleweight", "Welterweight"}),
    "h" * 16: ("Hugo Ferreira", {"Heavyweight"}),  # same name, far division
    "w" * 16: ("Wanda Ferreira", {"Women's Featherweight"}),  # other gender
    "o" * 16: ("Otto Other", {"Lightweight"}),
    "r" * 16: ("Roque Conceicao", {"Flyweight"}),
    "2" * 16: ("Fighter 2", {"Lightweight"}),
}


def test_the_ferreira_case_is_a_candidate():
    found = possible_veterans(["Carlos Diego Ferreira"], ["Lightweight"], DATASET)
    assert found == [("c" * 16, "Cezar Ferreira"), ("d" * 16, "Diego Ferreira")]


def test_suffixes_containment_and_word_boundaries():
    assert possible_veterans(["Roque Conceição Jr."], ["Flyweight"], DATASET) == [
        ("r" * 16, "Roque Conceicao")
    ]
    assert possible_veterans(["Diego"], ["Lightweight"], DATASET) == [
        ("d" * 16, "Diego Ferreira")
    ]
    assert possible_veterans(["Fighter 20"], ["Lightweight"], DATASET) == []


def test_an_unranked_bout_class_filters_nothing():
    found = possible_veterans(["Ana Ferreira"], ["Catch Weight"], DATASET)
    assert len(found) == 4


def test_shipped_dismissals_load_and_a_dismissal_needs_a_note(tmp_path):
    assert isinstance(load_dismissals(), set)
    path = tmp_path / "d.csv"
    path.write_text("provisional_id,fighter_id,note\nwp:X,aaaaaaaaaaaaaaaa,\n")
    with pytest.raises(ValueError, match="note"):
        load_dismissals(path)
    path.write_text("provisional_id,fighter_id,note\nwp:X,aaaaaaaaaaaaaaaa,checked\n")
    assert load_dismissals(path) == {("wp:X", "a" * 16)}
