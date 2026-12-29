# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.1] - 2026-12-29

### Added

- **`StageRuntime::establish_data_in` and `StageRuntime::run_data_phase_established`**, the two halves of `run_data_phase`. `run_data_phase` tries the session on the upstream transport once; if it fails, the call ends, and the control channel it was given ends with it. A stage server that takes its upstream connection from a listening port could therefore be ended by the first connection that was not the upstream stage: a health check, a probe, a scanner. Such a server can now call `establish_data_in` for each incoming connection until one completes the handshake, keeping its control channel meanwhile, and then `run_data_phase_established`. `run_data_phase` behaves as before.

### Fixed

- **A time limit that passes between the reports of two stages no longer leaves the pipeline tainted.** When the outputs of a request are in, `infer()` reads from each stage in turn the report that the request is done. If the time limit passed between two of these reports, the clean-up waited again for a report that had already been read. A stage reports once, so the wait ran to the end of `stage_drain_timeout` and the orchestrator answered `PipelineError::Tainted` from then on, although every stage had finished and nothing of the request was left on any channel. The clean-up now waits only for the stages that have not reported. The failure was on the safe side: a usable pipeline was refused, and no request got the data of another.

### Changed

- The crate and its three examples use `confidential-ml-transport` 0.7.1, which gives the memory of a large message back as soon as it is sent.

## [0.6.0] - 2026-12-27

**Upgrade every part of a pipeline together.** The handshake version of `confidential-ml-transport` changed, so an orchestrator or a stage built with 0.5.2 or earlier and one built with 0.6.0 cannot open a session with each other.

**Build a new pipeline after a request that did not end cleanly.** After an `infer()` that returned an error or was dropped, the orchestrator now answers `infer()` and `health_check()` with `PipelineError::Tainted`. Code that went on with the same pipeline after an error has to build a new one. The exception is a timeout whose clean-up completes; see the first entry below.

### Security

- **A request could be answered with the data of an earlier request.** The data channels carry no request number, and a request that left something behind on them was followed by a request that took it for its own. That happened when a stage failed on one of several micro-batches (the input of the later ones stayed unread), when the caller dropped the future of `infer()` (its output arrived later), and when the clean-up after a timeout ended before a delayed output had arrived or after a stage had reported an error. The caller then got a result that was computed from the earlier request, or that belonged to it, as a success. All earlier versions are affected, for callers that use a pipeline again after an `infer()` that failed, timed out or was dropped. `Orchestrator::infer` now marks the pipeline tainted when it puts a request on the wire, and takes the mark away only after an answer, or after a timeout whose clean-up saw every stage finish the request and read exactly the outputs that were still owed. In every other case further calls return `PipelineError::Tainted`, also after a failed request with a single micro-batch. Found in our own review.
- Raised the minimum `confidential-ml-transport` requirement to `0.7.0`. Its `SecureChannel` now detects encrypted messages that were removed on the way; earlier versions did not, so a tensor or an end marker removed between two parts of a pipeline could give a stage or the caller an incomplete or a merged input without an error from this library. The receiver notices a removal when the next message or the end of the connection arrives; if the last message is withheld and the connection stays open, it only sees silence, so keep the timeouts. Reported by Lei Peng, National University of Singapore (NUS) ([90ICEDA](https://github.com/90ICEDA)). Everything else that changed there is in the [transport's changelog](https://github.com/cyntrisec/confidential-ml-transport/blob/v0.7.0/CHANGELOG.md).
- Updated the `serde_json` entry of all four lockfiles to a patched release. The advisories that do not affect this crate are recorded with their reasons in `.cargo/audit.toml`.

### Changed

- The three example crates use `confidential-ml-transport` 0.7.0.
- `SECURITY.md` is shorter and says how to report a vulnerability.

## [0.5.2] - 2026-09-19

### Security

- Enabled CodeQL code scanning (Rust and Actions) on the repository; previously nothing scanned this codebase.
- Declared least-privilege `contents: read` permissions for the CI workflow, resolving five `actions/missing-workflow-permissions` findings.
- Enabled secret scanning, push protection, and Dependabot security updates.
- Refreshed all example lockfiles to patched dependency releases and added RustSec audits for the root and every example lockfile.
- CI and operator build scripts now reject stale lockfiles for the library and all three runnable examples.

### Changed

- Updated `rand` from `0.8` to `0.10`. `OsRng` is replaced by `SysRng`, and the request-ID counter seed now uses the fallible `TryRng` API, failing loudly if the operating system entropy source is unavailable. Entropy still comes directly from the OS.
- Updated `criterion` from `0.5` to `0.8` (development dependency, benchmarks only) and switched to `std::hint::black_box`.
- Refreshed compatible dependencies: `tokio` 1.53.1, `tokio-util` 0.7.19, `serde` 1.0.229, `serde_json` 1.0.151, `async-trait` 0.1.92, `thiserror` 2.0.20, `bytes` 1.12.1, `zeroize` 1.9.0.
- Moved CI to `actions/checkout@v7`.
- Declared Rust 1.85 as the core/default-feature MSRV and added an explicit MSRV CI job. Development benchmarks continue to use the newer toolchain required by Criterion 0.8.
- Excluded benchmark evidence, operational scripts, and nested example lockfiles from future crates.io packages while retaining them in the repository.

### Fixed

- The in-repo example crates pinned an older `confidential-ml-transport` git revision than the library and failed to compile with unsatisfied attestation trait bounds. All examples now use the published `0.6.2` release.
- Replaced a Rust 1.88-only helper in the relay-capture test so all-target Clippy remains compatible with the declared core Rust 1.85 MSRV.

## [0.5.1] - 2026-09-17

### Security

- Raised the minimum `confidential-ml-transport` requirement to `0.6.2`. The previous `^0.6` range permitted resolution to `0.6.0`/`0.6.1`, which predate the rejection of unsupported Nitro COSE critical headers; downstream builds now require the audited release.

### Changed

- Restored the `confidential-ml-transport` dependency to a published crates.io version after a temporary git-revision pin; the lockfile records the registry checksum for the audited release.

### Documentation

- Corrected current feature documentation: `mock` is no longer a default feature, and `azure-sev-snp` is listed explicitly.
- Clarified the scheduler as forward-only fill-drain inference scheduling, not training-style backward scheduling.
- Marked historical Nitro and TDX benchmark pages with security-posture caveats so performance artifacts are not mistaken for production attestation evidence.
- Updated current test-count documentation to match the crate state after the `confidential-ml-transport` 0.6.1 lockfile refresh.

## [0.5.0] - 2026-04-03

### Security

- **Manifest enforcement tightened** — stages can now declare `require_weight_hashes`, and manifest validation/runtime initialization reject stages that require weight hashes but omit them.
- **Control message decoding hardened** — legacy `from_bytes()` paths now enforce size limits and reject wrong-version envelopes instead of silently bypassing version checks.
- **Request IDs no longer timestamp-seeded** — orchestrator request IDs now come from an `OsRng`-seeded atomic counter, avoiding predictable startup values and per-process collisions.

### Changed

- Bumped `confidential-ml-transport` dependency from `0.5` to `0.6` — picks up protocol v4 transcript framing and additional transport hardening.
- `StageSpec` now exposes `require_weight_hashes: bool`; downstream struct literals must set it explicitly or use constructor helpers.
- Local development `.gitignore` now covers `.env`, key material, and `.target_codex*` build directories.

## [0.4.0] - 2026-03-15

### Security

- **Fail-closed measurement pinning** — `OrchestratorConfig` now defaults `require_measurements: true` in production. Empty `expected_measurements` with `require_measurements: true` is a hard error instead of a silent skip.
- **Tensor metadata zeroization** (SEC-705) — tensor metadata buffers are zeroized after send/forward to prevent residual data leakage.
- **5 audit findings hardened** — orchestrator and stage hardened against lifecycle race conditions, partial handle cleanup on init retry, and retry exhaustion error reporting now includes target address and attempt count.

### Changed

- Bumped `confidential-ml-transport` dependency from `0.4` to `0.5` — picks up fail-closed defaults, complete TDX DCAP, and 7 security fixes.
- Test count: ~82 → ~88.

## [0.3.1] - 2026-03-05

### Fixed

- **Protocol serialization hardened** — relay cleanup, error logging improvements, and formatting fixes.
- **Lifecycle guards** — `seq_len` validation, error-drain timeout, doc sync.
- **Partial stage handle cleanup** — `init()` now clears partial handles on retry failure.
- Bench gated behind `mock` feature, bench updated for mutual attestation API.

## [0.3.0] - 2026-02-28

### Security

- **Mock exclusion guard** — `compile_error!` prevents building with `mock` and production attestation features simultaneously.
- **`weight_hashes` enforcement** — shard manifest weight hashes are validated at stage initialization.
- **Data channel measurements** — inter-stage data channels now carry attestation measurements.

### Changed

- Bumped `confidential-ml-transport` dependency from `0.3` to `0.4` — picks up mutual attestation handshake v3 and `require_measurements`.
- Feature count: 7 (unchanged).
- Test count: ~51 → ~82.

## [0.2.2] - 2026-02-12

### Changed

- **Bumped `confidential-ml-transport` dependency** from `0.2` to `0.3` — picks up the `peer_attestation()` accessor and Azure SEV-SNP backend.
- **Azure SEV-SNP feature flag** (`azure-sev-snp`) — forwards to `confidential-ml-transport/azure-sev-snp` for Azure Confidential VM attestation.
- Feature count: 6 → 7 (added `azure-sev-snp`).

## [0.2.1] - 2026-02-12

### Added

- **GCP cross-VM benchmarks** — end-to-end GPT-2 pipeline across separate GCP c3-standard-4 VMs with encrypted TCP transport. Standard VMs, TDX VMs (mock attestation), and TDX VMs with real TDX attestation (configfs-tsm). 5 runs per configuration, statistical 95% CI.
- **Real TDX attestation benchmarks** — Phase 3 results showing ~4ms one-time attestation overhead, no per-token impact. TDX compute overhead ~15% vs standard VMs.
- **`tcp-tdx` feature** in GPT-2 pipeline example for real TDX attestation deployment.
- GCP benchmark scripts (`run_gcp.sh`, `bench_gcp.sh`, `cleanup_gcp.sh`).

## [0.2.0] - 2026-02-11

### Added

- **AMD SEV-SNP feature flag** (`sev-snp`) — forwards to `confidential-ml-transport/sev-snp` for SEV-SNP attestation backends.
- **Intel TDX feature flag** (`tdx`) — forwards to `confidential-ml-transport/tdx` for TDX attestation backends.
- CI feature matrix testing 7 feature combinations (expanded from 4).
- CI doc build check with `-D warnings` to catch broken doc links.
- `CHANGELOG.md`.

### Fixed

- **Test files missing feature gates** — added `#![cfg(feature = "mock")]` to all mock-dependent test files and `#![cfg(all(feature = "tcp", feature = "mock"))]` to `tcp_pipeline.rs`, so tests compile under any feature combination.
- **Broken doc links** — added `Self::` prefix to intra-doc method links in `orchestrator.rs` and `stage.rs`; escaped `[i]` index syntax in `relay.rs`.
- **`input_tensors.len() as u32` silent truncation** — replaced with `u32::try_from()` to return an explicit error when the micro-batch count exceeds `u32::MAX`.
- **`StageFailed` hardcoded `stage_idx: 0`** — both `recv_output_tensors` (orchestrator) and `recv_tensors` (stage) now report `stage_idx: usize::MAX` to indicate unknown origin, instead of falsely blaming stage 0.
- **`rand_request_id()` timestamp collisions** — replaced nanosecond timestamp with an atomic counter seeded from the clock, guaranteeing unique request IDs within a process.
- **Health check timeout did not taint pipeline** — `health_check()` now marks the pipeline as tainted on timeout, preventing subsequent requests from hitting a desynchronized protocol state.
- **Recursive async stack overflow in `wait_for_establish_data_channels`** — converted `Box::pin` recursion to a loop, eliminating stack overflow risk from many consecutive Ping messages.
- **Dead code cleanup** — removed unused `PipelineError::Relay(String)` variant and the error-discarding `From<StageError> for fmt::Error` impl.

### Changed

- Feature count: 4 → 6 (added `sev-snp`, `tdx`).
- Test count: 47 → 51.

## [0.1.0] - 2026-02-09

Initial release.

### Features

- Multi-enclave pipeline orchestration with forward-only fill-drain scheduling.
- JSON shard manifest with layer ranges, weight hashes, and expected attestation measurements.
- Two-phase `StageRuntime` and `Orchestrator` APIs for split control/data channel establishment.
- Configurable timeouts for health checks and inference requests with drain-on-timeout recovery.
- TCP deployment helpers with retry-connect and exponential backoff.
- Transparent bidirectional relay mesh for inter-stage data channels.
- Error sentinel propagation on data channels for stage failure unblocking.
- Pluggable `StageExecutor` trait for user-defined forward passes.
- Mock, TCP, VSock, and Nitro attestation feature flags (forwarded to `confidential-ml-transport`).

[0.6.1]: https://github.com/cyntrisec/confidential-ml-pipeline/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/cyntrisec/confidential-ml-pipeline/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/cyntrisec/confidential-ml-pipeline/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/cyntrisec/confidential-ml-pipeline/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/cyntrisec/confidential-ml-pipeline/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/cyntrisec/confidential-ml-pipeline/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/cyntrisec/confidential-ml-pipeline/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/cyntrisec/confidential-ml-pipeline/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/cyntrisec/confidential-ml-pipeline/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/cyntrisec/confidential-ml-pipeline/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/cyntrisec/confidential-ml-pipeline/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/cyntrisec/confidential-ml-pipeline/releases/tag/v0.1.0
