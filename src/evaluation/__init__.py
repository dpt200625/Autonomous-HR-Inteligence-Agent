def evaluate(*args, **kwargs):
    from .ragas_eval import evaluate as run_evaluation

    return run_evaluation(*args, **kwargs)


def write_report(*args, **kwargs):
    from .ragas_eval import write_report as run_report

    return run_report(*args, **kwargs)

__all__ = ["evaluate", "write_report"]
