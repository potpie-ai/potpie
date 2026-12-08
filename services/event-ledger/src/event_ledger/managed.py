"""Configuration for the DevOps-managed ECS tasks."""

from functools import lru_cache
import json
import os
import re

from psycopg.conninfo import conninfo_to_dict, make_conninfo

from event_ledger.transport import aws_client


def secret_json(name):
    return json.loads(
        aws_client("secretsmanager").get_secret_value(SecretId=name)["SecretString"]
    )


def database_schema():
    schema = os.environ.get("LEDGER_DB_SCHEMA", "potpie_ledger_staging")
    if (
        not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", schema)
        or schema == "public"
        or schema.startswith("pg_")
    ):
        raise ValueError("choose a dedicated ledger schema")
    return schema


def database_dsn(secret_arn):
    secret = secret_json(secret_arn)
    credentials = (
        conninfo_to_dict(secret["dsn"])
        if "dsn" in secret
        else {
            "user": secret["username"],
            "password": secret["password"],
        }
    )
    return make_conninfo(
        user=credentials["user"],
        password=credentials["password"],
        host=os.environ["PGHOST"],
        port=os.environ["PGPORT"],
        dbname=os.environ["PGDATABASE"],
        sslmode="verify-full",
        options=f"-c search_path={database_schema()}",
    )


@lru_cache(maxsize=3)
def provider(name="github"):
    prefix = os.environ["PROVIDER_SECRET_PREFIX"].rstrip("/")
    if not prefix:
        raise ValueError("empty provider secret prefix")
    return secret_json(f"{prefix}/{name}")


def setting(env_name, key, name="github"):
    value = os.environ.get(env_name) or provider(name)[key]
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError(f"missing required provider field {key}")
    return str(value)


def github_id(env_name, key):
    if value := os.environ.get(env_name):
        return value
    value = str(provider()[key])
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise ValueError(f"invalid provider ID {key}")
    return "github:" + value
