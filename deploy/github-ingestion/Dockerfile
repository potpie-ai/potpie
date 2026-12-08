FROM ghcr.io/astral-sh/uv:0.11.31 AS uv
FROM python:3.13-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /source
COPY services/event-ledger/pyproject.toml services/event-ledger/uv.lock services/event-ledger/README.md services/event-ledger/LICENSE ./
ENV UV_PROJECT_ENVIRONMENT=/opt/ledger UV_COMPILE_BYTECODE=1
RUN uv sync --locked --no-dev --extra lambda --no-install-project
COPY services/event-ledger/src ./src
RUN uv sync --locked --no-dev --extra lambda --no-editable
FROM python:3.13-slim
COPY --from=build /opt/ledger /opt/ledger
WORKDIR /app
COPY --chmod=0444 deploy/github-ingestion/rds-us-east-1-bundle.crt /opt/ledger/rds-us-east-1-bundle.pem
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PGSSLMODE=verify-full
ENV PGSSLROOTCERT=/opt/ledger/rds-us-east-1-bundle.pem
USER 10001:10001
EXPOSE 8443
ENTRYPOINT ["/opt/ledger/bin/python", "-m", "event_ledger"]
CMD ["api"]
