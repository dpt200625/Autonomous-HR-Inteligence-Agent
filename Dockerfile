FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml .
RUN python -m pip install --upgrade pip setuptools wheel
RUN python -m pip install --timeout 120 --retries 5 --no-cache-dir -e .
COPY src/ src/
COPY data/ data/
EXPOSE 8501
CMD ["streamlit", "run", "src/ui/app.py", "--server.address=0.0.0.0"]