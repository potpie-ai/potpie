"""Private ECS target TLS. The public hostname and trusted certificate live on the ALB."""

from datetime import UTC, datetime, timedelta
import os


def keypair():
    cert, key = os.getenv("LEDGER_TLS_CERT_PEM"), os.getenv("LEDGER_TLS_KEY_PEM")
    if cert and key:
        return cert.encode(), key.encode()
    if cert or key or not os.getenv("DATABASE_SECRET_ARN"):
        raise ValueError("supply the target TLS certificate and key together")

    return generate_keypair()


def generate_keypair():
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    private = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(UTC)
    subject = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "event-ledger.internal")]
    )
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(private.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=90))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("event-ledger.internal")]), False
        )
        .sign(private, hashes.SHA256())
    )
    return certificate.public_bytes(serialization.Encoding.PEM), private.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
