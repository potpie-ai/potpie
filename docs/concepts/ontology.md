---
title: Graph ontology
description: How Potpie identifies entities and decides which relationships can connect them.
sidebar:
  order: 24
---

The Potpie **ontology** is the set of rules for describing things in the context graph. It defines which entity types exist, how each entity is identified, and which relationships can connect two types. The ontology says that a service can have an owner. The graph in your pot says who that owner is.

## Give each entity one identity

An entity has a **type** and a **key**. `Service` is a type, and `service:payments` identifies one service. The display name is for people. The key lets Potpie attach many claims to the same service, even if one source calls it "Payments" and another calls it "Payments API".

Each type has its own key format. For example, `team:payments-platform` identifies a `Team`, and `repo:github.com/acme/payments` identifies a `Repository`. Before you write a relationship, run `potpie graph search-entities "payments"` to find an existing key. Reuse that key so that you do not create a duplicate entity.

## Read relationships in the right direction

A **predicate** names the relationship from its subject to its object. For example, the claim below reads as "the payments service is owned by the payments platform team":

```text
service:payments  OWNED_BY  team:payments-platform
```

`OWNED_BY` allows a `Service` or a `Repository` as the subject, and a `Team` or a `Person` as the object. The order matters. A claim with the team as the subject is not valid. `OWNED_BY` also allows one live owner at a time, so a new owner supersedes the previous one.

A relationship that the ontology allows is not proof that it is true. A claim that the team owns the service can cite an ownership file or a team decision. Check that source before you rely on the claim. See [Reading evidence](/products/potpie/concepts/reading-evidence/).

## Look up the rules for your version

The graph catalog lists the ontology that your version of Potpie uses:

```bash
potpie graph catalog --profile full
```

The catalog lists entity types, key formats, predicates, and the allowed subject and object types for each predicate. `full` is the default profile. Check the catalog when you are not sure how to model a relationship, or when the graph rejects a write.

You do not need to build these relationships yourself for everyday records. `potpie record --type decision` uses the ontology to store the decision and relate it to its scope. See [Record a decision or fix](/products/potpie/guides/using-context/#record-a-decision-or-fix).
