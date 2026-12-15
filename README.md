# Local Forecast Engine

## Adaptive beta 0.2.0-beta.1

The engine runs locally on CPU. One worker serves scheduled publications before previews and background jobs. Statistical references, a robust seasonal median and regularized regression work offline. Optional neural checkpoints require explicit approval and a successful local inference check. The HTTP API, queue, model cache and forecast archive remain independent of Home Assistant.

**Breaking changes.** The adaptive database lives in `/data/adaptive.sqlite3`. Preserve the previous database, installation identity, token and model cache. Back up the entire installation and restore the matching pair of components to roll back. Paused projects without additional inputs can be opened in expert mode. Recreate other legacy projects. Review Energy, the old card resource and automations.

## Home Assistant app

[Add the app repository](https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2FElijaht-dev%2Flocal-forecast-engine). Check the version and start **Local Forecast Engine**. Install [Local Forecast](https://github.com/Elijaht-dev/local-forecast) and confirm discovery under **Settings → Devices & services**. The app announces itself after its API is ready and retries temporary failures. Restart the app to retry. Port 8099 stays on the Supervisor network by default. Forecast Lab and the card ship with the integration.

The source bundle made by `scripts/package_app.py` is for development and builds locally. The repository app uses a prebuilt image. Before updating the app repository, run native CI on both architectures, publish a **new** version tag through the release workflow and verify anonymous pulls. See the [HA repository guide](https://contributors.home-assistant.io/apps/guides/repository/) and [discovery guide](https://contributors.home-assistant.io/apps/guides/services-discovery/).

## Standalone Docker

```sh
docker compose up -d --wait
docker compose exec local-forecast cat /data/api-token
```

For development, build with `docker build -t local-forecast-engine:local .` and set `LF_IMAGE=local-forecast-engine:local` in the Compose environment. You can also use a local tag loaded with `docker load`. Use `http://127.0.0.1:8099` from the host or HA in host network mode. Use `http://local-forecast:8099` from a shared Docker network.

The second command displays the generated API token. Send it in the `Authorization: Bearer <token>` header when calling `/v1` endpoints, or enter it in the Home Assistant pairing form. The sample Compose file binds the API to loopback. If HA is in Docker on the same machine, put both services on a shared Docker network and use the engine service's internal URL. For a separate machine, expose the port on a private interface or use an HTTPS reverse proxy and enter that URL when pairing.

The `/data` volume contains the database, installation ID, token, and model cache. Keep it across upgrades. Stop the engine before making a file-level copy. In HA OS, include the app in HA backups.

| Option | Default | Purpose |
| --- | --- | --- |
| `LF_RETENTION_DAYS` | 90 | Retain forecast results and selected observations for this many days |
| `LF_THREADS` | 2 | Maximum PyTorch inference threads |
| `LF_TOKEN` | Generated | Optional deployment token, at least 24 ASCII characters |

HA app users set equivalent options in the app Configuration tab.

## Models

| Model | Approximate checkpoint download | License |
| --- | ---: | --- |
| [Timestral-5M](https://huggingface.co/mistralai/Timestral-5M) | 21 MB | Modified MIT |
| [Timestral-28M](https://huggingface.co/mistralai/Timestral-28M) | 111 MB | Modified MIT |
| [Timestral-123M](https://huggingface.co/mistralai/Timestral-123M) | 490 MB | Modified MIT |
| [Timestral-209M](https://huggingface.co/mistralai/Timestral-209M) | 837 MB | Modified MIT |
| [Chronos-2](https://huggingface.co/amazon/chronos-2) | 478 MB | Apache-2.0 |

Install checkpoints explicitly in Forecast Lab. Inference reads pinned safetensors from the local cache. Persistence, previous-day, and previous-week baselines are built in and work before any weights are installed.

Start with 5M on small ARM64 hosts. Weight size differs from runtime memory. Use the comparison table to see sampled worker RSS on your device. The worker RSS includes loaded libraries and allocator memory.

### Earlier CPU measurements

The following benchmarks predate the adaptive preview. Repeat them on the target host before release.

One run per checkpoint from a cold worker, with weights already on disk, two inference threads, 672 hourly history intervals, and 48 forecast intervals. Runtime includes model loading. RSS measures the worker process and excludes HA, Supervisor, and the engine API process.

| Environment | Timestral-5M time / RSS | Chronos-2 time / RSS |
| --- | ---: | ---: |
| HA OS AMD64 VM, recorded target | 1.155 s / 300.5 MiB | 2.379 s / 875.9 MiB |
| Linux ARM64 container, synthetic target with covariates | 2.359 s / 313.5 MiB | 3.903 s / 897.0 MiB |

In a separate ARM64 run that switched checkpoints in the same worker, Timestral-28M, 123M, and 209M took 1.354 s, 1.506 s, and 2.392 s. Sampled worker RSS was 450.8 MiB, 992.3 MiB, and 1615.6 MiB.

#### Physical Raspberry Pi 4

Tested on a Raspberry Pi 4 Model B Rev 1.4 with 8 GB RAM, HA OS 18.5, Core 2026.11.1, and two inference threads. Each forecast used 672 synthetic hourly observations, one historical input, and one input with historical and future values to predict the next 48 hours. For each model the engine restarted after the weights were on disk. The cold forecast includes loading the model. Warm time is the median of the next three forecasts. RSS is the sampled peak for the worker process, with the highest of the three peaks shown for warm runs.

| Model | Cold forecast | Warm forecast | Cold peak RSS | Warm peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Timestral-5M | 8.604 s | 0.378 s | 291.1 MiB | 291.5 MiB |
| Timestral-28M | 10.445 s | 1.437 s | 412.6 MiB | 382.7 MiB |
| Timestral-123M | 18.667 s | 5.572 s | 1172.2 MiB | 751.0 MiB |
| Timestral-209M | 23.343 s | 10.068 s | 1828.3 MiB | 1090.7 MiB |
| Chronos-2 | 33.760 s | 2.886 s | 839.6 MiB | 854.5 MiB |

On this Pi, importing the PyTorch 2.10.0 CPU wheel from the v0.1.0 source build terminated the worker with `SIGILL`. The measurements above use PyTorch 2.11.0 on ARM64. All five models produced finite, ordered P10/P50/P90 values across the full horizon. A two-fold backtest compared Timestral-5M, Chronos-2, and the previous-day baseline on 96 common observations. [PyTorch's Raspberry Pi 4 issue](https://github.com/pytorch/pytorch/issues/176993)

## API v1

All `/v1` requests use a Bearer token. `/healthz` reports process readiness for health checks.

| Operation | Request |
| --- | --- |
| Pair and list models | `GET /v1/health`, `GET /v1/models` |
| Queue an explicit download | `POST /v1/models/{id}/install` |
| Queue forecast or backtest | `POST /v1/forecasts`, `POST /v1/backtests` |
| Inspect or cancel a job | `GET /v1/jobs/{id}`, `DELETE /v1/jobs/{id}` |
| Read latest published result and scores | `GET /v1/projects/{id}/forecast`, `GET /v1/projects/{id}/accuracy`, `GET /v1/projects/{id}/backtest` |
| Acknowledge HA delivery | `POST /v1/projects/{id}/delivered/{job}` |
| Revoke pending calculations and clear trial state | `DELETE /v1/projects/{id}/strategy` |

For automatic runs, use `model=auto`, `publish=true` and a unique configuration key. Clients enabling `confirm_delivery` must acknowledge each publication after delivery to make it eligible for scoring. Never reuse a key after changing authorized inputs or units. Choose retention longer than the forecast horizon and trial window. The default is 90 days.

A trial can promote after at least five distinct decision days, three distinct actual crossings for a crossing objective, no failed or late paired results, and a mean gain above both 0.01 and two estimated standard errors across days. These initial heuristics require calibration on real sensors. Scores for simulations use the available archived external inputs and are distinct from live trials. Optional background tasks may restart when preempted by a publication.

UTC interval starts are Unix seconds. The target and each historical input end just before the cutoff, while the first prediction starts at the cutoff. Null is a missing observation. Forecast results expose point values and model P10/P90 when available. Native solar output contains complete hourly intervals in Wh. `local_forecast_engine/contracts.py` is the request schema.

## Build and test

```sh
python -m pip install ".[test]"
python -m pytest -q
python -m ruff check .
docker build -t local-forecast-engine:local .
```

Use `python -m scripts.validate_scenarios` for deterministic, synthetic historical comparisons. The [CI workflow](.github/workflows/ci.yaml) runs `scripts/smoke_app.py` with a simulated Supervisor on a Docker network without Internet access.

Run `tests/smoke_container.py` with `LF_TOKEN` against a test engine on loopback port 18099. It installs the pinned checkpoints and verifies actual inference for both model families and the backtest path. CI has native Linux AMD64 and ARM64 jobs. The ARM64 job also imports PyTorch and runs a tensor operation under QEMU’s Cortex-A72 CPU model.

Original code is MIT licensed. The inference libraries and model weights retain their upstream licenses. The model download retains upstream license notices available in the checkpoint repositories.
