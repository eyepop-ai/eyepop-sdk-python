---
description: Credentials and environment variables
icon: gear
---

# Configuration

The SDK reads your API key from `EYEPOP_API_KEY`. Create one in the [dashboard](https://dashboard.eyepop.ai).

```shell
export EYEPOP_API_KEY=eyp_...
```

You can pass it directly instead, though the environment variable keeps it out of your source:

```python
endpoint = EyePopSdk.sync_worker(api_key="eyp_...", pop=pop)
```

If your backend already holds a short-lived token, pass it as `access_token=` instead of an API key. In pipeline mode the token is sent to the pipeline API as given. On a worker session (`is_pipeline_mode=False`) the Compute API, the default `eyepop_url`, requires an API key — a token alone raises `Compute API endpoint (https://compute.eyepop.ai) requires EYEPOP_API_KEY` — so `session_uuid` and `EYEPOP_SESSION_UUID` are ignored on the token path, and a persistent Deployment needs `api_key`. In pipeline mode `session_uuid` raises `ValueError`.

### Optional variables

| Variable | Description |
| --- | --- |
| `EYEPOP_PIPELINE_MODE` | Worker endpoints run on the pipeline API by default. Set to `false` to run on a worker session instead, which the two variables below and the section on persistent Deployments need. Local mode is a worker session unless this is `true`. A named Pop or a session UUID raises `ValueError` in pipeline mode. |
| `EYEPOP_POP_ID` | Worker session only: named Pop to run. Defaults to `transient`. A named Pop raises `ValueError` in pipeline mode. |
| `EYEPOP_SESSION_UUID` | Worker session only: attach to a persistent Deployment instead of creating a transient session. Raises `ValueError` in pipeline mode. |
| `EYEPOP_ACCOUNT_UUID` | The account to work in. Required for some Data API calls, and names the account a worker's compute session runs for when the API key does not (same as `account_id=`). `EYEPOP_ACCOUNT_ID` is still read when this is unset, with a `DeprecationWarning`. |
| `EYEPOP_URL` | Override the API base URL: the compute API, which mints the token. |
| `EYEPOP_ENV` | Pipeline mode: `staging`, `production` or `local` picks the pipeline API and the compute API that mints the token. The `pipeline_api_url` argument wins over it for the pipeline API. A named compute API (`eyepop_url` or `EYEPOP_URL`) means it is not read: that compute API names the pipeline API in its `/v1/configs`. An unknown value raises `ValueError` when it is read. |
| `EYEPOP_PIPELINE_WAIT_TIMEOUT` | Pipeline mode: how many seconds a refused socket (HTTP 503 or 429 from a pipeline API at capacity) is retried, waiting the `Retry-After` it names plus jitter, before `PipelineOverloadedException`. Defaults to 600; `0` does not wait. The first wait is logged at `WARNING`. A script or test suite that should fail fast sets `0` or a few seconds. |
| `EYEPOP_LOG_LEVEL` | Log verbosity for the `eyepop` logger tree. Unset, the SDK installs no handler of its own and its records fall through to your application's logging configuration. `eyepop.requests` stays at `WARNING` unless the level is `DEBUG`; `LOG_LEVEL` is accepted as a fallback. |

### Transient and persistent sessions

A worker session is deprecated: opening one warns with a `DeprecationWarning`, and pipeline mode replaces it. This section and the next describe it, so they pass `is_pipeline_mode=False` or set `EYEPOP_PIPELINE_MODE=false`. In the default pipeline mode there is no session: the endpoint opens a socket to the pipeline API and sets your `pop` on it.

With no session UUID and a `pop` — the flow every example here uses — the SDK creates a new **transient** session each time it connects, and deletes the pipeline it created on exit. It does not delete the session itself. This is the right default for building and testing.

With no `pop`, the SDK reuses an existing non-persistent session when one is available, and leaves both it and its pipeline untouched on exit.

To run against a persistent Deployment, pass its session UUID. The Pop is fixed when the Deployment is created, so you do not pass one:

```python
with EyePopSdk.sync_worker(session_uuid="<your-session-uuid>", is_pipeline_mode=False) as endpoint:
    result = endpoint.upload("photo.jpg").predict()
```

### Local mode

An [on-premise instance](https://docs.eyepop.ai/developer-documentation/cli/on-premise) serves the EyePop runtime on your own machine. **Local mode** points the SDK at the instance on `http://127.0.0.1:8080` instead of the cloud and sends no account credentials — the instance is already registered to your account, and reaching the loopback port is what authorizes the client.

Whether you pass a `pop` depends on how the instance was set up; `eyepop instance status` shows it. Both ways need `eyepop` 4.1.2 or later.

**Without a boot Pop**, set up with `eyepop instance init` and neither `--pop` nor `--ability` (EyePop CLI 0.33.0 or later): pass your Pop, as you would in the cloud. The endpoint runs it on a pipeline of its own and stops it when it disconnects. Endpoints with different Pops run side by side:

```python
from eyepop import EyePopSdk
from eyepop.worker.worker_types import InferenceComponent, Pop

pop = Pop(components=[InferenceComponent(ability="eyepop.person:latest")])

with EyePopSdk.sync_worker(is_local_mode=True, pop=pop) as endpoint:
    result = endpoint.upload("image.jpg").predict()
    print(result)
```

The first endpoint with a new model waits while the instance downloads it.

**With a boot Pop**, chosen with `eyepop instance init --pop` or `--ability` and changed with `eyepop instance set`: every endpoint shares that Pop, so do not pass one.

```python
from eyepop import EyePopSdk

with EyePopSdk.sync_worker(is_local_mode=True) as endpoint:
    result = endpoint.upload("image.jpg").predict()
    print(result)
```

`EYEPOP_LOCAL_MODE=true` in the environment selects it without the argument. Local mode reaches the instance on port 8080 by default, as a worker session: an instance has no pipeline API. A pipeline API you run yourself on `http://127.0.0.1:9002` is local mode with pipeline mode turned on: `is_pipeline_mode=True`, `EYEPOP_PIPELINE_MODE=true`, `pipeline_api_url` or `EYEPOP_ENV=local`. Pass `eyepop_url` for an instance on another port or host:

```python
endpoint = EyePopSdk.sync_worker(
    is_local_mode=True,
    eyepop_url="http://127.0.0.1:9090",
)
```

With a boot Pop, the endpoint runs on the instance's own pipeline and leaves it running when it disconnects. Either way, reuse one connected endpoint for many images rather than connecting for each.

### Next steps

* [Running Inference](inference.md) — process files, streams, URLs, and video
* [Composable Pops](composable-pops.md) — chain models into a pipeline
* [On-Premise Instances](https://docs.eyepop.ai/developer-documentation/cli/on-premise) — set up an instance with the CLI to run local mode against
