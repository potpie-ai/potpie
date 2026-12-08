"""Operator-authorized streams indexed by identity from the signed provider body."""

from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Binding:
    feed_id: str
    account: str
    source: str


class Routes:
    def __init__(self, bindings):
        self.by_account = defaultdict(list)
        self.by_source = defaultdict(list)
        for binding in (bindings,) if isinstance(bindings, Binding) else bindings:
            self.by_account[binding.account].append(binding)
            self.by_source[binding.account, binding.source].append(binding)

    def match(self, account, source):
        return self.by_source.get((account, source), ())

    def account(self, account):
        return self.by_account.get(account, ())
