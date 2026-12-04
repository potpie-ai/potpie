#!/usr/bin/env bash
# Publish the receiver and collector image from a checkout or the staging source bundle.
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: $0 <private ECR repository URI>" >&2
    exit 2
fi
uri=$1
registry_pattern='^([0-9]{12})\.dkr\.ecr\.([a-z0-9-]+)\.amazonaws\.com(\.cn)?/([a-z0-9][a-z0-9._/-]*)$'
if [[ ! $uri =~ $registry_pattern ]]; then
    echo 'Expected a private ECR repository URI without a tag or digest.' >&2
    exit 2
fi
account=${BASH_REMATCH[1]}
region=${BASH_REMATCH[2]}
repository=${BASH_REMATCH[4]}
registry=${uri%%/*}
cd "$(dirname "$0")/../.."
if [[ -f SOURCE_REVISION ]]; then
    revision=$(cat SOURCE_REVISION)
else
    revision=$(git rev-parse HEAD)
fi
[[ $revision =~ ^[0-9a-f]{40}$ ]] || { echo 'Invalid source revision.' >&2; exit 1; }

case "${LEDGER_IMAGE_ARCH:-$(uname -m)}" in
    aarch64|arm64) cpu=arm64; ecs_arch=ARM64 ;;
    x86_64|amd64) cpu=amd64; ecs_arch=X86_64 ;;
    *) echo 'Choose amd64 or arm64 with LEDGER_IMAGE_ARCH.' >&2; exit 1 ;;
esac
tag="git-$revision-$cpu"
image_id_args=(--region "$region" --registry-id "$account" --repository-name "$repository" --image-ids "imageTag=$tag")
lookup_digest() {
    local result digest failure
    result=$(aws ecr batch-get-image "${image_id_args[@]}" \
        --query '[images[0].imageId.imageDigest, failures[0].failureCode]' --output text) || return 1
    read -r digest failure <<<"$result"
    if [[ $digest =~ ^sha256:[0-9a-f]{64}$ ]]; then
        echo "$digest"
    elif [[ $failure != ImageNotFound ]]; then
        echo "ECR image lookup failed: $failure" >&2
        return 1
    fi
}

build_context() {
    local -a inputs
    inputs=(deploy/github-ingestion/Dockerfile deploy/github-ingestion/rds-us-east-1-bundle.crt pyproject.toml uv.lock
        potpie/context-engine/pyproject.toml potpie/integrations/pyproject.toml
        potpie/parsing/pyproject.toml scripts/packaging/falkordblite/pyproject.toml
        potpie/context-engine/src/event_ledger)
    if [[ -f SOURCE_REVISION ]]; then
        tar -cf - "${inputs[@]}"
    else
        git archive "$revision" -- "${inputs[@]}"
    fi
}

export AWS_PAGER=''
digest=$(lookup_digest)
if [[ -z $digest ]]; then
    build_context | docker buildx build --load --provenance=false --platform "linux/$cpu" --label "org.opencontainers.image.revision=$revision" \
        -f deploy/github-ingestion/Dockerfile -t "$uri:$tag" -
    docker run --rm --platform "linux/$cpu" "$uri:$tag" --help
    docker run --rm --platform "linux/$cpu" --entrypoint /opt/ledger/bin/python "$uri:$tag" \
        -c 'from event_ledger.writer import handler; from event_ledger.recovery import recover; import boto3, awslambdaric; from jwt.algorithms import RSAAlgorithm; import psycopg'
    aws ecr get-login-password --region "$region" | docker login --username AWS --password-stdin "$registry"
    docker push "$uri:$tag"
    digest=$(lookup_digest)
    [[ -n $digest ]] || { echo 'ECR has not returned a digest for the pushed image.' >&2; exit 1; }
fi
printf 'Image=%s@%s\nArchitecture=%s\n' "$uri" "$digest" "$ecs_arch"
