"""Where a local daemon listens, importable without an HTTP client."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True, slots=True)
class RuntimeEndpoint:
    kind: Literal["uds", "tcp"]
    address: str
    port: int | None = None

    def __post_init__(self) -> None:
        if self.kind == "uds":
            if self.port is not None:
                raise ValueError("Unix-domain endpoints cannot carry a TCP port")
            if not Path(self.address).is_absolute():
                raise ValueError("Unix-domain socket paths must be absolute")
            return
        try:
            address = ipaddress.ip_address(self.address)
        except ValueError as exc:
            raise ValueError("TCP endpoint address must be a loopback IP") from exc
        if not address.is_loopback:
            raise ValueError("daemon TCP endpoint must be loopback-only")
        if self.port is None or not 0 < self.port <= 65535:
            raise ValueError("TCP endpoint requires a valid port")

    @property
    def display(self) -> str:
        if self.kind == "uds":
            return self.address
        host = f"[{self.address}]" if ":" in self.address else self.address
        return f"{host}:{self.port}"


__all__ = ["RuntimeEndpoint"]
