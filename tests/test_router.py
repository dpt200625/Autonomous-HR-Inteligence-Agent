import pytest

from src.agents.router import route_query


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is the paid time off policy?", "RAG_ROUTE"),
        ("How many employees are in each department?", "SQL_ROUTE"),
        ("Compare remote work policy with employee locations", "HYBRID_ROUTE"),
    ],
)
def test_route_query(question, expected):
    assert route_query(question) == expected
