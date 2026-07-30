FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md main.py ./
COPY src/ src/
RUN python -m pip install --upgrade pip setuptools wheel
RUN python -m pip install --timeout 120 --retries 5 \
    --trusted-host pypi.org \
    --trusted-host files.pythonhosted.org \
    .
EXPOSE 8501
CMD ["streamlit", "run", "src/ui/app.py", "--server.address=0.0.0.0"]
