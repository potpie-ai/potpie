"""GitHub webhook authentication shared by ingestion entry points."""

import hashlib
import hmac


def verify_github_signature(
    body: bytes | bytearray, signature: str | None, secret: str
) -> bool:
    if not signature or not signature.isascii() or not signature.startswith("sha256="):
        return False
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature, f"sha256={expected}")
