from src.database import Base, get_engine, seed_database
from src.sql_engine.text_to_sql import TextToSQLEngine


def make_engine(tmp_path):
    engine = get_engine(str(tmp_path / "hr.db"))
    Base.metadata.create_all(engine)
    seed_database(num_employees=5, num_candidates=3, num_positions=2, engine=engine)
    return engine


def test_employee_count_query(tmp_path):
    result = TextToSQLEngine(make_engine(tmp_path)).execute("How many employees are there?")
    assert result.error is None
    assert result.rows == [{"employee_count": 5}]


def test_rejects_mutating_sql():
    try:
        TextToSQLEngine.validate_query("DELETE FROM employees")
    except ValueError:
        return
    raise AssertionError("Mutating SQL must be rejected")


def test_highest_salary_returns_one_employee(tmp_path):
    result = TextToSQLEngine(make_engine(tmp_path)).execute("Who has the highest salary?")
    assert result.error is None
    assert len(result.rows) == 1
    assert "LIMIT 1" in result.query
