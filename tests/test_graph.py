import src.agents.graph as graph_module
from src.agents.graph import HRAgent


def test_sql_graph_route(tmp_path, monkeypatch):
    from src.database import Base, get_engine, seed_database

    engine = get_engine(str(tmp_path / "hr.db"))
    Base.metadata.create_all(engine)
    seed_database(num_employees=4, num_candidates=2, num_positions=1, engine=engine)
    monkeypatch.setattr(graph_module, "TextToSQLEngine", lambda: __import__(
        "src.sql_engine.text_to_sql", fromlist=["TextToSQLEngine"]
    ).TextToSQLEngine(engine))
    result = HRAgent().ask("How many employees are there?")
    assert result["route"] == "SQL_ROUTE"
    assert "4" in result["final_answer"]


def test_rag_graph_route(monkeypatch):
    monkeypatch.setattr(
        graph_module,
        "search_hr_policies",
        lambda query, top_k: [{"documents": "Employees may work remotely two days per week.", "metadatas": {"title": "Remote Work Policy"}}],
    )
    result = HRAgent().ask("What is the remote work policy?")
    assert result["route"] == "RAG_ROUTE"
    assert result["sources"] == ["Remote Work Policy"]


def test_hybrid_keeps_sql_answer_when_policy_retrieval_fails(tmp_path, monkeypatch):
    from src.database import Base, get_engine, seed_database

    engine = get_engine(str(tmp_path / "hr.db"))
    Base.metadata.create_all(engine)
    seed_database(num_employees=3, num_candidates=1, num_positions=1, engine=engine)
    monkeypatch.setattr(
        graph_module,
        "TextToSQLEngine",
        lambda: __import__(
            "src.sql_engine.text_to_sql", fromlist=["TextToSQLEngine"]
        ).TextToSQLEngine(engine),
    )
    monkeypatch.setattr(
        graph_module,
        "search_hr_policies",
        lambda query, top_k: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    result = HRAgent().ask("Compare remote work policy with employee locations")
    assert result["route"] == "HYBRID_ROUTE"
    assert "Current HR data:" in result["final_answer"]
    assert "I could not complete the database query" not in result["final_answer"]
