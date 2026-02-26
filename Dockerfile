FROM python:3.12-slim

WORKDIR /app

# System deps for cvxpy (GLPK) and pyarrow
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ libglpk-dev glpk-utils && \
    rm -rf /var/lib/apt/lists/*

# Copy everything, then install (package needs source for build)
COPY pyproject.toml ./
COPY bess_arbitrage/ bess_arbitrage/
COPY .streamlit/ .streamlit/
RUN pip install --no-cache-dir ".[gui,charts]"

EXPOSE 8501

ENTRYPOINT ["streamlit", "run", "bess_arbitrage/app.py", \
            "--server.port=8501", \
            "--server.address=0.0.0.0", \
            "--server.headless=true", \
            "--server.fileWatcherType=none"]
