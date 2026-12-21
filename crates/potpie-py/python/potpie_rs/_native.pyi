from __future__ import annotations

from types import ModuleType

PROTOCOL_VERSION: int
GRAPH_CONTRACT_VERSION: str
ONTOLOGY_VERSION: str
parsing: ModuleType

class NativeEngine:
    @staticmethod
    def open(
        home_dir: str,
        durability: str = "strict",
        max_open_pots: int = 64,
    ) -> NativeEngine: ...
    @staticmethod
    def in_memory() -> NativeEngine: ...
    @property
    def backend_profile(self) -> str: ...
    @property
    def is_closed(self) -> bool: ...
    @property
    def home_dir(self) -> str | None: ...
    def close(self) -> None: ...
    def dispatch(
        self,
        pot_id: str,
        operation: str,
        payload_json: str = "{}",
        actor_id: str = "python",
    ) -> tuple[bool, str]: ...
    def create_pot(self, name: str, set_active: bool = True) -> str: ...
    def list_pots(self) -> str: ...
    def use_pot(self, pot_ref: str) -> str: ...
    def archive_pot(self, pot_ref: str) -> str: ...

class NativeEndpoint:
    @staticmethod
    def open(
        home_dir: str,
        bearer_token: str,
        host_id: str = "managed-host",
        stateless: bool = True,
        max_request_bytes: int | None = None,
    ) -> NativeEndpoint: ...
    def handle(
        self,
        body: bytes,
        headers: dict[str, str],
    ) -> tuple[int, dict[str, str], bytes]: ...
    def drain_and_stop(self) -> None: ...

def py_slugify(text: str) -> str: ...
def py_normalize_external_id(text: str) -> str: ...
def py_mint_entity_key(
    label: str,
    kind: str,
    value: str,
    extra_parts: list[str] | None = None,
) -> str: ...
def py_validate_entity_key(label: str, key: str) -> bool: ...
def py_pot_dir_name(pot_id: str) -> str: ...
def py_make_claim_key(
    pot_id: str,
    subgraph: str,
    subject_key: str,
    predicate: str,
    object_component: str,
    discriminator: str | None = None,
    environment: str | None = None,
) -> str: ...
def py_operation_catalog_fingerprint() -> str: ...
def py_ontology_catalog_json() -> str: ...
