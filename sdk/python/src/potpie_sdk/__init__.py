"""Python client for the Potpie context graph.

It talks to the local ``potpie-daemon``, which it starts through the installed
``potpie`` command, or to a managed host::

    from potpie_sdk import PotpieClient

    client = PotpieClient()
    found = client.search("why do we retry webhooks")
    if found.ok:
        for item in found.value["items"]:
            print(item)
    else:
        print(found.error.message, found.error.recommended_next_action)
"""

from potpie_sdk._client import PotpieClient
from potpie_sdk._outcome import Error, Failure, Outcome, Success

__all__ = ["Error", "Failure", "Outcome", "PotpieClient", "Success"]
