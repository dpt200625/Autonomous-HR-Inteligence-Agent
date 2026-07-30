from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.database import Base, Candidate, Employee, Position, get_engine, seed_database


def test_seed_database_meets_plan_counts(tmp_path):
    engine = get_engine(str(tmp_path / "hr.db"))
    Base.metadata.create_all(engine)
    seed_database(num_employees=50, num_candidates=20, num_positions=10, engine=engine)
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Employee)) == 50
        assert session.scalar(select(func.count()).select_from(Candidate)) == 20
        assert session.scalar(select(func.count()).select_from(Position)) == 10
