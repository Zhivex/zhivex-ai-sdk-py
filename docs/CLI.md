# Zhivex CLI And Local Playground

Version `0.16.0` adds the beta `zhivex` command for trusted local agent modules.

An agent reference uses `module:attribute`. Importing it executes that module's Python code, like loading an ASGI application, so only load reviewed local code.

```bash
zhivex inspect my_app.agents:support_agent
zhivex run my_app.agents:support_agent --prompt "Draft a reply"
zhivex run my_app.agents:support_agent --prompt "Draft a reply" --json
zhivex eval my_app.agents:support_agent --dataset evals/support.json
zhivex eval my_app.agents:support_agent \
  --dataset evals/support.json \
  --repetitions 5 \
  --max-concurrency 4 \
  --min-pass-rate 0.95 \
  --output-json artifacts/evaluation.json \
  --output-junit artifacts/evaluation.xml
```

Install API dependencies to serve an agent:

```bash
pip install "zhivex-ai-sdk[api]"
zhivex serve my_app.agents:support_agent --model-alias support
```

The Responses-compatible server binds to `127.0.0.1:8000` by default. A2A uses the official SDK extra:

```bash
pip install "zhivex-ai-sdk[a2a]"
zhivex serve my_app.agents:support_agent \
  --protocol a2a \
  --public-url https://agents.example.com \
  --agent-version 1.0.0
```

Set `ZHIVEX_SERVE_TOKEN` to require `Authorization: Bearer <token>` on every request. `--auth-token-env NAME` reads the token from another variable and fails if it is empty. With A2A, the public agent card stays readable.

```bash
export ZHIVEX_SERVE_TOKEN="$(openssl rand -hex 32)"
zhivex serve my_app.agents:support_agent --host 0.0.0.0
```

Without a token, `zhivex serve` refuses non-loopback hosts. Pass `--allow-unauthenticated` only when a proxy or gateway already authenticates requests, for example inside a container. The command then prints a warning at startup. A reverse proxy that forwards to a loopback bind also needs a token or its own authentication.

For a local browser UI:

```bash
zhivex playground my_app.agents:support_agent --model-alias default
```

Open `http://127.0.0.1:8000`. The playground uses the same `/v1/responses`
streaming endpoint as the host. The command rejects non-loopback `--host`
values; use `zhivex serve` behind application-owned authentication and normal
deployment controls when remote access is required.

The CLI server and playground are development conveniences. Apart from the optional shared bearer token in `zhivex serve`, they do not add authentication, TLS, distributed rate limiting, tenant-scoped persistence, secret management, audit retention, or an approval UI. Keep loopback binding for local work. Production deployments should create the app in application code, provide authorization, and run it through the organization's normal ASGI, gateway, IAM, network, and observability controls.

## Generate a durable application (Beta)

`zhivex init my-agent --backend postgres` creates a single new directory with an
async application, pinned requirements, environment placeholders, health/readiness
CLI probes and an approval example. `--backend sqlite` is the default local path.
Names must be a single directory component; existing directories and symlinks are
rejected. There is no overwrite flag, automatic install, hidden global state or
telemetry. Generated README instructions cover checks, operating boundaries and
upgrade/rollback. See the [installed walkthrough](./QUICKSTART.md#installed-durable-walkthrough).
`zhivex init` has been in the published package since 0.24.0.
