---
title: Telemetry and privacy
description: The Potpie CLI and daemon send no telemetry. How to keep a choice for other Potpie releases.
sidebar:
  order: 74
---

## What is collected

Nothing. The `potpie` and `potpie-daemon` programs send no crash reports, usage metrics, or analytics. Potpie 2.1 and earlier, the Python releases, send them unless you turn them off.

Potpie uses the network only for these tasks:

- `potpie setup` downloads the embedding model and ONNX Runtime once. To download nothing, run `potpie setup --embeddings local`.
- The login commands and the integrations call the service that you name, such as GitHub or Linear.
- When you select a managed host, commands send their requests to it.
- `potpie ledger` reads the event feed that you configure.

## Your saved choice

The setting that Potpie 2.1 and earlier use still exists, so one choice applies to both releases on your machine:

```bash
potpie telemetry status
potpie telemetry disable
potpie telemetry enable
```

The setting is stored in `~/.config/potpie/telemetry/settings.json`, or under `XDG_CONFIG_HOME` if you set it. To block telemetry in one environment, such as CI, set `POTPIE_TELEMETRY_DISABLED=1`. It overrides the saved choice, and `potpie telemetry status` then shows `blocked`.
