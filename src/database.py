from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
import re
from typing import Iterable, Optional

from faker import Faker
from sqlalchemy import Column, Date, DateTime, Integer, String, Text, create_engine, delete
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import settings

DATA_DIR = Path(settings.db_path).parent
DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_engine(db_path: str = settings.db_path):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False}, future=True)


SessionLocal = sessionmaker(bind=get_engine(), expire_on_commit=False, future=True)


class Base(DeclarativeBase):
    pass


class Employee(Base):
    __tablename__ = "employees"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    role = Column(String(255), nullable=False)
    department = Column(String(128), nullable=False)
    salary = Column(Integer, nullable=False)
    skills = Column(Text, nullable=False)
    email = Column(String(255), nullable=False, unique=True)
    hire_date = Column(Date, nullable=False)
    location = Column(String(128), nullable=False)
    bio = Column(Text, nullable=False)


class Candidate(Base):
    __tablename__ = "candidates"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    desired_role = Column(String(255), nullable=False)
    experience_years = Column(Integer, nullable=False)
    email = Column(String(255), nullable=False, unique=True)
    phone = Column(String(64), nullable=False)
    status = Column(String(64), nullable=False)
    applied_date = Column(Date, nullable=False)
    resume_summary = Column(Text, nullable=False)


class Position(Base):
    __tablename__ = "positions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    title = Column(String(255), nullable=False)
    department = Column(String(128), nullable=False)
    salary_min = Column(Integer, nullable=False)
    salary_max = Column(Integer, nullable=False)
    requirements = Column(Text, nullable=False)


class HRPolicy(Base):
    __tablename__ = "hr_policies"

    id = Column(Integer, primary_key=True, autoincrement=True)
    title = Column(String(255), nullable=False)
    summary = Column(Text, nullable=False)
    pdf_path = Column(String(1024), nullable=False)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)


def create_tables(engine=None):
    engine = engine or get_engine()
    Base.metadata.create_all(engine)


def reset_tables(engine=None):
    engine = engine or get_engine()
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


def seed_database(
    num_employees: int = 60,
    num_candidates: int = 25,
    num_positions: int = 12,
    engine=None,
):
    fake = Faker()
    engine = engine or get_engine()

    departments = [
        "People Operations",
        "Talent Acquisition",
        "Learning & Development",
        "Compensation & Benefits",
        "Diversity & Inclusion",
        "Employee Experience",
    ]
    locations = ["New York", "San Francisco", "Austin", "London", "Berlin", "Singapore"]
    statuses = ["Applied", "Phone Screen", "Interview", "Offer", "Hired", "Rejected"]
    skills = ["Python", "SQL", "Recruiting", "People Analytics", "Leadership", "Communication"]

    with Session(engine) as session:
        session.execute(delete(Employee))
        session.execute(delete(Candidate))
        session.execute(delete(Position))
        session.commit()

        for _ in range(num_employees):
            employee = Employee(
                name=fake.name(),
                role=fake.job(),
                department=fake.random_element(departments),
                salary=fake.random_int(min=55000, max=190000, step=1000),
                skills=", ".join(fake.random_elements(skills, length=3, unique=True)),
                email=fake.unique.email(),
                hire_date=fake.date_between(start_date="-6y", end_date="today"),
                location=fake.random_element(locations),
                bio=fake.paragraph(nb_sentences=3),
            )
            session.add(employee)

        for _ in range(num_candidates):
            candidate = Candidate(
                name=fake.name(),
                desired_role=fake.job(),
                experience_years=fake.random_int(min=1, max=15),
                email=fake.unique.email(),
                phone=fake.phone_number(),
                status=fake.random_element(statuses),
                applied_date=fake.date_between(start_date="-90d", end_date="today"),
                resume_summary=fake.paragraph(nb_sentences=4),
            )
            session.add(candidate)

        for _ in range(num_positions):
            salary_min = fake.random_int(min=50000, max=130000, step=5000)
            session.add(
                Position(
                    title=fake.job(),
                    department=fake.random_element(departments),
                    salary_min=salary_min,
                    salary_max=salary_min + fake.random_int(min=15000, max=60000, step=5000),
                    requirements=", ".join(fake.random_elements(skills, length=3, unique=True)),
                )
            )

        session.commit()


def insert_policy_records(policy_paths: Iterable[Path], engine=None):
    engine = engine or get_engine()
    with Session(engine) as session:
        for path in policy_paths:
            record = HRPolicy(
                title=re.sub(r"^\d+[\s_-]*", "", path.stem).replace("_", " ").title(),
                summary="Auto-generated HR policy document for model training and retrieval.",
                pdf_path=str(path),
                created_at=datetime.utcnow(),
            )
            session.add(record)
        session.commit()


if __name__ == "__main__":
    create_tables()
    seed_database()
    print(f"SQLite database created and seeded at {settings.db_path}")
