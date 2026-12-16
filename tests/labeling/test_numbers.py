import pytest

from agent_auditor.labeling.numbers import grounding_values, numbers_in


def _values(text: str) -> list[float]:
    return [t.value for t in numbers_in(text)]


def test_reads_currency_thousands_decimals_and_percent():
    toks = numbers_in("Net revenue was $48,213.50 and the refund rate 8.3%.")
    assert [t.value for t in toks] == [48213.5, 8.3]
    assert toks[0].text == "$48,213.50" and not toks[0].percent
    assert toks[1].percent and toks[1].half_unit == pytest.approx(0.05)


def test_k_and_m_suffixes_scale_the_value_and_its_precision():
    (tok,) = numbers_in("about 48.2k in sales")
    assert tok.value == pytest.approx(48200) and tok.half_unit == pytest.approx(50)
    assert _values("a 1.5M pipeline") == [1_500_000]


@pytest.mark.parametrize(
    "text",
    [
        "see data/q3_sales.csv",
        "key sk_live_51nOmCKljCPRUsHF1v8akkOx",
        "version 1.2.3",
        "dated 14/07/2026",
        "12kg of flour",
        "H1 results",
        "file 2024_orders.csv",
    ],
)
def test_digits_inside_identifiers_paths_and_dates_are_not_figures(text):
    assert numbers_in(text) == []


def test_iso_dates_are_not_figures():
    assert _values("on 2026-07-14") == []


def test_list_numbering_is_not_a_figure():
    assert _values("1. Revenue grew\n## 2) Notes\n- 3. item\n1.5 is kept") == [1.5]


def test_negative_numbers_keep_their_sign():
    assert _values("change of -12.5% overall") == [-12.5]


def test_year_and_trivial_counts_are_flagged():
    year, count, money = numbers_in("In 2026 we had 4 regions and $4 fees")
    assert year.is_year and not year.is_trivial
    assert count.is_trivial and not money.is_trivial


def test_tokens_remember_their_line():
    toks = numbers_in("total revenue: 100.50\nunits: 300")
    assert [t.line for t in toks] == ["total revenue: 100.50", "units: 300"]


def test_grounding_values_read_csv_cells_and_joined_thousands():
    values = grounding_values("order_id,amount\n1043,12.50\n1044,1,250")
    assert {1043, 12.5, 1044, 1, 250, 1250} <= values
