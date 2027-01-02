"""Focused Beta namespaces for APIs that the package root also exports.

Each submodule re-exports the same objects available from :mod:`zhivex_ai`.
Importing from here makes the Beta compatibility level visible.

- :mod:`zhivex_ai.beta.agents`: agent guardrails, approval policies, safety and subagent helpers
- :mod:`zhivex_ai.beta.audio`: speech and transcription APIs
- :mod:`zhivex_ai.beta.foundation`: message helpers, content parts and custom model contracts
- :mod:`zhivex_ai.beta.middleware`: model middleware, caches and circuit breakers
- :mod:`zhivex_ai.beta.models`: the bundled model catalog and provider capability discovery
- :mod:`zhivex_ai.beta.native`: provider-native tools, data payloads and resource clients
- :mod:`zhivex_ai.beta.observability`: tracing, OpenTelemetry and cost estimation
- :mod:`zhivex_ai.beta.skills`: packaged skill loading, installation and execution
- :mod:`zhivex_ai.beta.ui`: UI message parsing and serialization
"""
