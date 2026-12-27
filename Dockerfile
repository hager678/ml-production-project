FROM python:3.15-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev

COPY production_app ./production_app
COPY run.py ./

ENV PATH="/app/.venv/bin:$PATH"

# Train at build time so a clean clone gets a reproducible model.
RUN python run.py train

EXPOSE 8000
CMD ["uvicorn", "production_app.api:app", "--host", "0.0.0.0", "--port", "8000"]
