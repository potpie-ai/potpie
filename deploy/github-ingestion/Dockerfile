FROM ghcr.io/astral-sh/uv:0.11.31 AS uv
FROM python:3.13-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /source
COPY uv.lock pyproject.toml ./
COPY potpie/context-engine/pyproject.toml potpie/context-engine/
COPY potpie/integrations/pyproject.toml potpie/integrations/
COPY potpie/parsing/pyproject.toml potpie/parsing/
COPY scripts/packaging/falkordblite/pyproject.toml scripts/packaging/falkordblite/
RUN uv export --frozen --package potpie-context-engine --extra http --extra postgres --extra ledger-github --extra ledger-aws --no-dev --no-emit-workspace --format requirements-txt --output-file /tmp/requirements.txt \
    && uv venv /opt/ledger \
    && uv --no-config pip install --python /opt/ledger/bin/python --require-hashes -r /tmp/requirements.txt
FROM python:3.13-slim
COPY --from=build /opt/ledger /opt/ledger
WORKDIR /app
COPY potpie/context-engine/src/event_ledger /app/event_ledger
COPY --chmod=0444 deploy/github-ingestion/rds-us-east-1-bundle.crt /opt/ledger/rds-us-east-1-bundle.pem
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PGSSLMODE=verify-full
ENV PGSSLROOTCERT=/opt/ledger/rds-us-east-1-bundle.pem
USER 10001:10001
EXPOSE 8443
ENTRYPOINT ["/opt/ledger/bin/python", "-m", "event_ledger"]
CMD ["api"]
