---
title: Graph ontology
description: How Potpie identifies entities and decides which relationships can connect them.
sidebar:
  order: 24
---

Potpie’s **ontology** is the set of rules for describing things in the context
graph. It defines which kinds of entities you can name, how to identify them,
and which relationships can connect them. The ontology says that a service can
have an owner; the graph in your pot says who that owner is.

## Give each entity one identity

An entity has a **type** and a **key**. `Service` is a type; `service:payments`
identifies one service. The display name is for people. The key is what lets
Potpie attach multiple facts to the same service, even if one source calls it
“Payments” and another calls it “Payments API.”

Key formats vary by type. For example, `team:payments-platform` identifies a
`Team`, while `repo:github.com/acme/payments` identifies a `Repository`.
Before writing a relationship, use `potpie graph search-entities "payments"`
to find and reuse an existing key rather than creating a duplicate.

## Read relationships in the right direction

A **predicate** names the relationship from its subject to its object. For
example, `service:payments` → `OWNED_BY` → `team:payments-platform` reads as
“the payments service is owned by the payments platform team.” `OWNED_BY`
allows a `Service` or `Repository` as the subject and a `Team` or `Person` as
the object. Putting the team first is not an equivalent way to write it.

A permitted relationship is not proof. A claim that the team owns the
service can cite an ownership file or a team decision. That source, not the
fact that the relationship fits the ontology, is what you check before
relying on it. See [Reading evidence](/products/potpie/concepts/reading-evidence/).

## Look up the rules for your version

```bash
potpie graph catalog --profile full
```

The catalog lists entity types, key formats, predicates, and the allowed
subject and object types for each predicate. Check it when you’re not sure
how to model a relationship or why a graph write was rejected.

For everyday notes and decisions, you don’t need to assemble these
relationships yourself. A structured `potpie record --type decision` uses
the ontology to record the decision and relate it to its scope. See
[Record a learning](/products/potpie/guides/using-context/#record-a-learning).
