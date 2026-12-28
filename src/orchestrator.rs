use std::time::Duration;

use bytes::Bytes;
use confidential_ml_transport::{
    AttestationProvider, AttestationVerifier, Message, OwnedTensor, SecureChannel, SessionConfig,
};
use tokio::io::{AsyncRead, AsyncWrite};
use tracing::{debug, info, warn};
use zeroize::Zeroize;

use crate::error::PipelineError;
use crate::manifest::ShardManifest;
use crate::protocol::{OrchestratorMsg, StageMsg, DEFAULT_MAX_CONTROL_MESSAGE_BYTES};
use crate::relay::RelayHandle;
use crate::stage::ERROR_SENTINEL;

/// Configuration for the orchestrator.
///
/// # Security profile
///
/// The default configuration uses `require_measurements: true`, matching the
/// transport layer's `SecurityProfile::Production`. This means `init()` will
/// return an error if no stage has `expected_measurements` configured.
///
/// For tests and development, use [`OrchestratorConfig::development()`] which
/// sets `require_measurements: false` and uses the transport layer's
/// `Development` security profile.
pub struct OrchestratorConfig {
    pub session_config: SessionConfig,
    /// Timeout for health-check pings (default: 10 seconds).
    pub health_check_timeout: Duration,
    /// Timeout for a single inference request (default: 60 seconds).
    pub infer_timeout: Duration,
    /// Retry policy for TCP connections (used by TCP helpers).
    pub tcp_retry_policy: confidential_ml_transport::RetryPolicy,
    /// How long to wait per stage for RequestDone/RequestError during drain (default: 5s).
    pub stage_drain_timeout: Duration,
    /// Overall bound on draining data_out after stages have finished (default: 2s).
    pub data_drain_timeout: Duration,
    /// If no data arrives for this long on data_out, consider it drained (default: 200ms).
    pub data_quiet_period: Duration,
    /// Timeout for per-stage shutdown acknowledgement (default: 10 seconds).
    pub shutdown_timeout: Duration,
    /// If true, `init()` returns an error when no stage has `expected_measurements`.
    ///
    /// **Default: `true`** (fail-closed). Set to `false` only for development
    /// and testing environments where TEE attestation is unavailable.
    pub require_measurements: bool,
    /// Maximum size (in bytes) for a single control message.
    /// Messages exceeding this limit are rejected before deserialization.
    /// Default: 4 MiB.
    pub max_control_message_bytes: usize,
}

impl Default for OrchestratorConfig {
    fn default() -> Self {
        Self {
            session_config: SessionConfig::default(),
            health_check_timeout: Duration::from_secs(10),
            infer_timeout: Duration::from_secs(60),
            tcp_retry_policy: confidential_ml_transport::RetryPolicy::default(),
            stage_drain_timeout: Duration::from_secs(5),
            data_drain_timeout: Duration::from_secs(2),
            data_quiet_period: Duration::from_millis(200),
            shutdown_timeout: Duration::from_secs(10),
            require_measurements: true,
            max_control_message_bytes: DEFAULT_MAX_CONTROL_MESSAGE_BYTES,
        }
    }
}

impl OrchestratorConfig {
    /// Create an `OrchestratorConfig` suitable for development and testing.
    ///
    /// Sets `require_measurements` to `false` and uses the transport layer's
    /// `Development` security profile, allowing pipelines to run without TEE
    /// attestation measurements.
    ///
    /// # Security warning
    ///
    /// Do **not** use this in production. It disables measurement enforcement
    /// at both the pipeline and transport layers.
    pub fn development() -> Self {
        Self {
            session_config: SessionConfig::development(),
            require_measurements: false,
            ..Self::default()
        }
    }

    /// Validate configuration values.
    pub fn validate(&self) -> crate::error::Result<()> {
        if self.stage_drain_timeout.is_zero() {
            return Err(PipelineError::Protocol(
                "stage_drain_timeout must be > 0".into(),
            ));
        }
        if self.data_drain_timeout.is_zero() {
            return Err(PipelineError::Protocol(
                "data_drain_timeout must be > 0".into(),
            ));
        }
        if self.data_quiet_period.is_zero() {
            return Err(PipelineError::Protocol(
                "data_quiet_period must be > 0".into(),
            ));
        }
        if self.infer_timeout.is_zero() {
            return Err(PipelineError::Protocol("infer_timeout must be > 0".into()));
        }
        if self.health_check_timeout.is_zero() {
            return Err(PipelineError::Protocol(
                "health_check_timeout must be > 0".into(),
            ));
        }
        if self.max_control_message_bytes == 0 {
            return Err(PipelineError::Protocol(
                "max_control_message_bytes must be > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Result of an inference request.
#[derive(Debug)]
pub struct InferenceResult {
    /// Output tensors from the final stage, grouped by micro-batch.
    pub outputs: Vec<Vec<OwnedTensor>>,
}

/// Handle to a connected stage.
struct StageHandle<T> {
    stage_idx: usize,
    control: SecureChannel<T>,
}

/// Lifecycle state for the orchestrator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrchestratorState {
    Created,
    Initialized,
    Ready,
}

/// Host-side pipeline controller.
///
/// Connects to all stages, verifies attestation, manages the pipeline lifecycle,
/// and dispatches inference requests.
pub struct Orchestrator<T> {
    config: OrchestratorConfig,
    manifest: ShardManifest,
    stages: Vec<StageHandle<T>>,
    relay_handles: Vec<RelayHandle>,
    data_in: Option<SecureChannel<T>>,
    data_out: Option<SecureChannel<T>>,
    tainted: bool,
    /// Outputs (one per micro-batch) of the request in flight that have not
    /// been read from `data_out` yet. The clean-up after a timeout must read
    /// exactly this many.
    outputs_owed: u32,
    /// How many stages, counted from the first, have reported the request in
    /// flight done, with that report read from their control channel. A stage
    /// reports once, so the clean-up after a timeout must wait for the
    /// remaining stages only.
    reports_read: usize,
    state: OrchestratorState,
}

impl<T: AsyncRead + AsyncWrite + Unpin + Send> Orchestrator<T> {
    pub fn new(config: OrchestratorConfig, manifest: ShardManifest) -> crate::error::Result<Self> {
        manifest.validate()?;
        config.validate()?;
        Ok(Self {
            config,
            manifest,
            stages: Vec::new(),
            relay_handles: Vec::new(),
            data_in: None,
            data_out: None,
            tainted: false,
            outputs_owed: 0,
            reports_read: 0,
            state: OrchestratorState::Created,
        })
    }

    /// Set the inference timeout (useful for tests).
    pub fn set_infer_timeout(&mut self, timeout: Duration) {
        self.config.infer_timeout = timeout;
    }

    /// Set the health-check timeout (useful for tests).
    pub fn set_health_check_timeout(&mut self, timeout: Duration) {
        self.config.health_check_timeout = timeout;
    }

    /// Returns true if the pipeline is tainted and cannot process further requests:
    /// an earlier request did not end cleanly (see [`infer`](Self::infer)).
    pub fn is_tainted(&self) -> bool {
        self.tainted
    }

    /// Abort all relay tasks and clear the handles list.
    fn abort_and_clear_relays(&mut self) {
        for relay in &self.relay_handles {
            relay.abort();
        }
        self.relay_handles.clear();
    }

    /// Initialize the pipeline: connect control channels, verify attestation,
    /// send Init, and wait for all stages to be Ready.
    pub async fn init(
        &mut self,
        control_transports: Vec<T>,
        provider: &dyn AttestationProvider,
        verifier: &dyn AttestationVerifier,
    ) -> crate::error::Result<()> {
        if self.state != OrchestratorState::Created {
            return Err(PipelineError::Protocol(
                "init() must be called exactly once, in Created state".into(),
            ));
        }

        // Clear any partial state from a previous failed init() attempt.
        self.stages.clear();

        let num_stages = self.manifest.stages.len();
        if control_transports.len() != num_stages {
            return Err(PipelineError::Protocol(format!(
                "expected {num_stages} control transports, got {}",
                control_transports.len()
            )));
        }

        info!(num_stages, "orchestrator: connecting control channels");

        for (i, transport) in control_transports.into_iter().enumerate() {
            let mut session_config = self.config.session_config.clone();

            if !self.manifest.stages[i].expected_measurements.is_empty() {
                let measurements =
                    self.manifest.stages[i]
                        .to_expected_measurements()
                        .map_err(|e| {
                            PipelineError::Protocol(format!(
                                "invalid measurements for stage {i}: {e}"
                            ))
                        })?;
                session_config.expected_measurements = Some(measurements);
            }

            let channel = SecureChannel::connect_with_attestation(
                transport,
                provider,
                verifier,
                session_config,
            )
            .await
            .map_err(PipelineError::Transport)?;

            info!(stage = i, "orchestrator: control channel established");
            self.stages.push(StageHandle {
                stage_idx: i,
                control: channel,
            });
        }

        let activation_spec_json = serde_json::to_string(&self.manifest.activation_spec)
            .map_err(|e| PipelineError::Protocol(format!("activation_spec serialize: {e}")))?;

        for (i, stage) in self.stages.iter_mut().enumerate() {
            let stage_spec_json = serde_json::to_string(&self.manifest.stages[i])
                .map_err(|e| PipelineError::Protocol(format!("stage_spec serialize: {e}")))?;

            let msg = OrchestratorMsg::Init {
                stage_spec_json,
                activation_spec_json: activation_spec_json.clone(),
                num_stages,
            };

            stage
                .control
                .send(msg.to_bytes()?)
                .await
                .map_err(PipelineError::Transport)?;
        }

        let max_bytes = self.config.max_control_message_bytes;
        for stage in &mut self.stages {
            let msg = recv_stage_msg(&mut stage.control, max_bytes).await?;
            match msg {
                StageMsg::Ready { stage_idx } if stage_idx == stage.stage_idx => {
                    info!(stage = stage_idx, "orchestrator: stage ready");
                }
                StageMsg::Ready { stage_idx } => {
                    return Err(PipelineError::Protocol(format!(
                        "stage {} reported Ready with wrong stage_idx {stage_idx}",
                        stage.stage_idx
                    )));
                }
                other => {
                    return Err(PipelineError::Protocol(format!(
                        "expected Ready from stage {}, got {other:?}",
                        stage.stage_idx
                    )));
                }
            }
        }

        {
            let has_any = self
                .manifest
                .stages
                .iter()
                .any(|s| !s.expected_measurements.is_empty());
            if !has_any {
                if self.config.require_measurements {
                    return Err(PipelineError::Protocol(
                        "require_measurements is set but no stage has expected_measurements — \
                         attestation cannot verify enclave identity"
                            .into(),
                    ));
                }
                warn!(
                    "no expected_measurements configured for any stage — \
                       attestation will not verify enclave identity"
                );
            }
        }

        self.state = OrchestratorState::Initialized;
        info!("orchestrator: all stages initialized");
        Ok(())
    }

    /// Establish data channels between stages.
    ///
    /// This is a convenience method that calls [`Self::send_establish_data_channels`]
    /// followed by [`Self::complete_data_channels`]. For TCP deployments where data
    /// transports must be connected between the two calls, use them separately.
    ///
    /// - `data_in_transport`: orchestrator connects (initiator) to stage 0's data_in (responder)
    /// - `data_out_transport`: last stage connects (initiator) to orchestrator's acceptor (responder)
    /// - `provider`: attestation provider for the orchestrator's responder role on data_out
    pub async fn establish_data_channels(
        &mut self,
        data_in_transport: T,
        data_out_transport: T,
        relay_handles: Vec<RelayHandle>,
        provider: &dyn AttestationProvider,
        verifier: &dyn AttestationVerifier,
    ) -> crate::error::Result<()> {
        self.send_establish_data_channels().await?;
        self.complete_data_channels(
            data_in_transport,
            data_out_transport,
            relay_handles,
            provider,
            verifier,
        )
        .await
    }

    /// Send EstablishDataChannels to all stages.
    ///
    /// After this returns, every stage is waiting for its data transports to
    /// connect. The caller should then provide the actual TCP/VSock transports
    /// and call [`Self::complete_data_channels`].
    pub async fn send_establish_data_channels(&mut self) -> crate::error::Result<()> {
        if self.state != OrchestratorState::Initialized {
            return Err(PipelineError::Protocol(
                "send_establish_data_channels() requires Initialized state (call init() first)"
                    .into(),
            ));
        }

        let num_stages = self.stages.len();

        for (i, stage) in self.stages.iter_mut().enumerate() {
            let msg = OrchestratorMsg::EstablishDataChannels {
                has_upstream: i > 0,
                has_downstream: i < num_stages - 1,
            };
            stage
                .control
                .send(msg.to_bytes()?)
                .await
                .map_err(PipelineError::Transport)?;
        }

        info!("orchestrator: sent EstablishDataChannels to all stages");
        Ok(())
    }

    /// Complete data channel establishment after transports have been connected.
    ///
    /// Must be called after [`Self::send_establish_data_channels`].
    pub async fn complete_data_channels(
        &mut self,
        data_in_transport: T,
        data_out_transport: T,
        relay_handles: Vec<RelayHandle>,
        provider: &dyn AttestationProvider,
        verifier: &dyn AttestationVerifier,
    ) -> crate::error::Result<()> {
        if self.state != OrchestratorState::Initialized {
            return Err(PipelineError::Protocol(
                "complete_data_channels() requires Initialized state".into(),
            ));
        }

        // Store relay handles but abort them if any subsequent setup step fails.
        self.relay_handles = relay_handles;

        // Connect data_in to stage 0 (orchestrator = initiator, stage 0 = responder).
        // Apply stage 0's measurements so the data channel verifies the same
        // enclave identity as the control channel.
        let mut data_in_config = self.config.session_config.clone();
        if !self.manifest.stages[0].expected_measurements.is_empty() {
            data_in_config.expected_measurements = Some(
                self.manifest.stages[0]
                    .to_expected_measurements()
                    .map_err(|e| {
                        self.abort_and_clear_relays();
                        PipelineError::Protocol(format!(
                            "invalid measurements for stage 0 data_in: {e}"
                        ))
                    })?,
            );
        }
        self.data_in = Some(
            SecureChannel::connect_with_attestation(
                data_in_transport,
                provider,
                verifier,
                data_in_config,
            )
            .await
            .map_err(|e| {
                self.abort_and_clear_relays();
                PipelineError::Transport(e)
            })?,
        );

        // Accept data_out from last stage (last stage = initiator, orchestrator = responder).
        // Apply last stage's measurements — with mutual attestation (transport v0.4),
        // the responder verifies the initiator's attestation during handshake.
        let last_idx = self.manifest.stages.len() - 1;
        let mut data_out_config = self.config.session_config.clone();
        if !self.manifest.stages[last_idx]
            .expected_measurements
            .is_empty()
        {
            data_out_config.expected_measurements = Some(
                self.manifest.stages[last_idx]
                    .to_expected_measurements()
                    .map_err(|e| {
                        self.abort_and_clear_relays();
                        PipelineError::Protocol(format!(
                            "invalid measurements for stage {last_idx} data_out: {e}"
                        ))
                    })?,
            );
        }
        self.data_out = Some(
            SecureChannel::accept_with_attestation(
                data_out_transport,
                provider,
                verifier,
                data_out_config,
            )
            .await
            .map_err(|e| {
                self.abort_and_clear_relays();
                PipelineError::Transport(e)
            })?,
        );

        let max_bytes = self.config.max_control_message_bytes;
        for stage in &mut self.stages {
            let msg = recv_stage_msg(&mut stage.control, max_bytes).await?;
            match msg {
                StageMsg::DataChannelsReady { stage_idx } if stage_idx == stage.stage_idx => {
                    info!(stage = stage_idx, "orchestrator: data channels ready");
                }
                StageMsg::DataChannelsReady { stage_idx } => {
                    return Err(PipelineError::Protocol(format!(
                        "stage {} reported DataChannelsReady with wrong stage_idx {stage_idx}",
                        stage.stage_idx
                    )));
                }
                other => {
                    return Err(PipelineError::Protocol(format!(
                        "expected DataChannelsReady from stage {}, got {other:?}",
                        stage.stage_idx
                    )));
                }
            }
        }

        self.state = OrchestratorState::Ready;
        info!("orchestrator: all data channels established");
        Ok(())
    }

    /// Access the shard manifest.
    pub fn manifest(&self) -> &ShardManifest {
        &self.manifest
    }

    /// Run an inference request through the pipeline.
    ///
    /// Sends input tensors to stage 0, receives output tensors from the last stage.
    /// If a stage fails, it sends an error sentinel on the data channel, which
    /// unblocks the output receiver. The orchestrator then reads the actual error
    /// from the control channel.
    ///
    /// The data channels carry no request number, so the pipeline can be used
    /// again only when a request has left nothing behind on them. That is the
    /// case after a call that returned `Ok`, and after a timeout whose clean-up
    /// saw every stage finish the request and read every output that was
    /// still owed. In every other case the pipeline is marked tainted and
    /// further calls return `PipelineError::Tainted`: when a stage reported an
    /// error, when a channel failed, when the clean-up after a timeout could
    /// not finish, and when the future returned by this function was dropped
    /// before it completed. Build a new pipeline then.
    ///
    /// Subject to `OrchestratorConfig::infer_timeout`.
    pub async fn infer(
        &mut self,
        input_tensors: Vec<Vec<OwnedTensor>>,
        seq_len: u32,
    ) -> crate::error::Result<InferenceResult> {
        if self.state != OrchestratorState::Ready {
            return Err(PipelineError::Protocol(
                "infer() requires Ready state (call init() then establish_data_channels() first)"
                    .into(),
            ));
        }
        if self.tainted {
            return Err(PipelineError::Tainted);
        }

        let request_id = rand_request_id();
        let timeout = self.config.infer_timeout;

        match tokio::time::timeout(
            timeout,
            self.infer_inner(request_id, input_tensors, seq_len),
        )
        .await
        {
            Ok(result) => result,
            Err(_) => {
                warn!(request_id, "orchestrator: inference timed out, draining");
                self.drain_timed_out_infer(request_id).await;
                Err(PipelineError::Timeout("inference timed out".into()))
            }
        }
    }

    async fn infer_inner(
        &mut self,
        request_id: u64,
        mut input_tensors: Vec<Vec<OwnedTensor>>,
        seq_len: u32,
    ) -> crate::error::Result<InferenceResult> {
        let num_micro_batches = u32::try_from(input_tensors.len()).map_err(|_| {
            PipelineError::Protocol(format!(
                "too many micro-batches: {} exceeds u32::MAX",
                input_tensors.len()
            ))
        })?;

        if num_micro_batches == 0 {
            return Ok(InferenceResult {
                outputs: Vec::new(),
            });
        }

        if seq_len > self.manifest.activation_spec.max_seq_len {
            return Err(PipelineError::Protocol(format!(
                "seq_len {} exceeds manifest max_seq_len {}",
                seq_len, self.manifest.activation_spec.max_seq_len
            )));
        }

        let data_in = self
            .data_in
            .as_mut()
            .ok_or_else(|| PipelineError::Protocol("data channels not established".into()))?;
        let data_out = self
            .data_out
            .as_mut()
            .ok_or_else(|| PipelineError::Protocol("data channels not established".into()))?;

        // From here on the request has parts on the wire. The data channels
        // carry no request number, so until every part is known to be consumed
        // the pipeline must not carry another request. The mark is taken away
        // only where that is known; it stays when this call fails and when its
        // future is dropped.
        self.tainted = true;
        self.outputs_owed = num_micro_batches;
        self.reports_read = 0;

        // Send StartRequest to all stages.
        for stage in &mut self.stages {
            let msg = OrchestratorMsg::StartRequest {
                request_id,
                num_micro_batches,
                seq_len,
            };
            stage
                .control
                .send(msg.to_bytes()?)
                .await
                .map_err(PipelineError::Transport)?;
        }

        debug!(
            request_id,
            num_micro_batches, "orchestrator: sending input tensors"
        );

        // Send input tensors to stage 0.
        for mb_tensors in &input_tensors {
            for t in mb_tensors {
                data_in
                    .send_tensor(t.as_ref())
                    .await
                    .map_err(PipelineError::Transport)?;
            }
            data_in
                .send(Bytes::from_static(b"END"))
                .await
                .map_err(PipelineError::Transport)?;
        }

        // SEC-705: Explicitly clear input tensor metadata after sending.
        // OwnedTensor.data is bytes::Bytes (Arc-backed) — cannot reliably zeroize
        // the shared allocation. Dropping releases our reference count.
        for mb_tensors in &mut input_tensors {
            for tensor in mb_tensors.iter_mut() {
                tensor.name.zeroize();
                tensor.shape.zeroize();
            }
        }
        drop(input_tensors);

        // Receive output tensors from last stage.
        // If a stage failed, it sends an ERR sentinel on its data_out, which
        // propagates through relays and surfaces here as a StageFailed error.
        let output_result =
            receive_all_outputs(data_out, num_micro_batches, &mut self.outputs_owed).await;

        match output_result {
            Ok(outputs) => {
                // Success: collect RequestDone confirmations from all stages.
                // Tolerant: skip stale Pongs and wrong-request-id messages.
                let max_bytes = self.config.max_control_message_bytes;
                for stage in &mut self.stages {
                    let msg =
                        recv_stage_msg_tolerant(&mut stage.control, Some(request_id), max_bytes)
                            .await?;
                    match msg {
                        StageMsg::RequestDone { request_id: rid } if rid == request_id => {
                            // Counted before the next await: if the time
                            // limit ends this call while it waits for a later
                            // stage, the clean-up must not wait for this
                            // report again.
                            self.reports_read += 1;
                            debug!(stage = stage.stage_idx, "orchestrator: stage done");
                        }
                        StageMsg::RequestError {
                            request_id: rid,
                            error,
                        } if rid == request_id => {
                            return Err(PipelineError::RequestFailed {
                                request_id,
                                reason: format!("stage {} error: {}", stage.stage_idx, error),
                            });
                        }
                        other => {
                            return Err(PipelineError::Protocol(format!(
                                "expected RequestDone/RequestError for {request_id} from stage {}, got {other:?}",
                                stage.stage_idx
                            )));
                        }
                    }
                }

                // Every output has been read and every stage has reported the
                // request done: nothing of it is left on any channel.
                self.tainted = false;
                info!(request_id, "orchestrator: inference complete");
                Ok(InferenceResult { outputs })
            }
            Err(PipelineError::StageFailed { .. }) => {
                // A stage sent an error sentinel. Read control channels for details.
                // Use per-stage timeout so backpressure-stuck stages don't block the entire drain.
                let drain_timeout = self.config.stage_drain_timeout;
                let max_bytes = self.config.max_control_message_bytes;
                for stage in &mut self.stages {
                    match tokio::time::timeout(
                        drain_timeout,
                        recv_stage_msg_tolerant(&mut stage.control, Some(request_id), max_bytes),
                    )
                    .await
                    {
                        Ok(Ok(StageMsg::RequestError {
                            request_id: rid,
                            error,
                        })) if rid == request_id => {
                            return Err(PipelineError::RequestFailed {
                                request_id,
                                reason: format!("stage {} error: {}", stage.stage_idx, error),
                            });
                        }
                        Ok(Ok(_)) => continue,
                        Ok(Err(_)) => continue,
                        Err(_) => {
                            debug!(
                                stage = stage.stage_idx,
                                "error drain: stage stuck, skipping"
                            );
                            continue;
                        }
                    }
                }
                // If no stage reported an error explicitly, return generic failure.
                Err(PipelineError::RequestFailed {
                    request_id,
                    reason: "stage failed (no error details on control channel)".into(),
                })
            }
            Err(e) => Err(e),
        }
    }

    /// Drain stale protocol state after an inference timeout.
    ///
    /// The pipeline is tainted when this is called and stays so unless both
    /// steps succeed.
    ///
    /// Step 1: Wait for each stage to send RequestDone on control, except the
    ///         stages whose RequestDone was read before the time limit passed.
    ///         A stage that reports RequestError, or does not respond within
    ///         `stage_drain_timeout`, leaves the pipeline tainted: such a stage
    ///         may not have read all of its input.
    /// Step 2: Read the outputs that the request still owed from data_out, then
    ///         wait for the channel to be quiet. Fewer or more outputs than
    ///         owed, any other message, or frames still pending after
    ///         `data_drain_timeout` leave the pipeline tainted.
    async fn drain_timed_out_infer(&mut self, request_id: u64) {
        let stage_drain_timeout = self.config.stage_drain_timeout;
        let data_drain_timeout = self.config.data_drain_timeout;
        let data_quiet_period = self.config.data_quiet_period;
        let max_bytes = self.config.max_control_message_bytes;

        // Step 1: Drain control channels. `reports_read` stages have reported
        // already and will not report again.
        for i in self.reports_read..self.stages.len() {
            let stage_idx = self.stages[i].stage_idx;
            let result = tokio::time::timeout(
                stage_drain_timeout,
                drain_control_until_request_complete(
                    &mut self.stages[i].control,
                    request_id,
                    max_bytes,
                ),
            )
            .await;

            match result {
                Ok(Ok(RequestEnd::Done)) => {
                    self.reports_read = i + 1;
                    debug!(stage = stage_idx, "drain: stage finished");
                }
                Ok(Ok(RequestEnd::Failed)) => {
                    // A stage that gave up on the request may have left part of
                    // its input unread, and nothing here can take it away.
                    warn!(
                        stage = stage_idx,
                        "drain: stage reported an error, tainting pipeline"
                    );
                    self.tainted = true;
                    return;
                }
                Ok(Err(e)) => {
                    warn!(stage = stage_idx, error = %e, "drain: stage control error, tainting");
                    self.tainted = true;
                    return;
                }
                Err(_) => {
                    warn!(stage = stage_idx, "drain: stage stuck, tainting pipeline");
                    self.tainted = true;
                    return;
                }
            }
        }

        // Step 2: Drain data_out.
        // Every stage has reported the request done, so the last stage has sent
        // all of its outputs, and exactly `outputs_owed` of them have not been
        // read. A quiet channel alone does not show that they have arrived:
        // whoever carries the data can hold it back for longer than the quiet
        // period. Returns true only if exactly the owed outputs were read and
        // nothing else was on the channel.
        if let Some(data_out) = self.data_out.as_mut() {
            let owed = self.outputs_owed;
            let drain_result = tokio::time::timeout(data_drain_timeout, async {
                let mut seen: u32 = 0;
                loop {
                    match tokio::time::timeout(data_quiet_period, data_out.recv()).await {
                        Ok(Ok(Message::Tensor(_))) => {
                            debug!("drain: discarding stale tensor");
                        }
                        Ok(Ok(Message::Data(data))) if data.as_ref() == b"END" => {
                            seen = seen.saturating_add(1);
                        }
                        Ok(Ok(_)) => {
                            warn!("drain: unexpected message on data_out");
                            return false;
                        }
                        Ok(Err(e)) => {
                            warn!(error = %e, "drain: data_out recv error");
                            return false;
                        }
                        Err(_) => {
                            // Quiet period elapsed.
                            if seen != owed {
                                warn!(
                                    seen,
                                    owed, "drain: data_out is quiet but the outputs do not add up"
                                );
                            }
                            return seen == owed;
                        }
                    }
                }
            })
            .await;

            match drain_result {
                Ok(true) => {} // Drained cleanly.
                Ok(false) => {
                    warn!("drain: data_out not clean, tainting pipeline");
                    self.tainted = true;
                    return;
                }
                Err(_) => {
                    warn!(
                        ?data_drain_timeout,
                        "drain: data_out still has pending frames, tainting pipeline"
                    );
                    self.tainted = true;
                    return;
                }
            }
        }

        // Every stage finished the request and every output it produced has
        // been read: nothing of it is left on any channel.
        self.outputs_owed = 0;
        self.tainted = false;
        info!(request_id, "drain: completed successfully");
    }

    /// Send a health-check ping to all stages.
    ///
    /// Subject to `OrchestratorConfig::health_check_timeout`.
    pub async fn health_check(&mut self) -> crate::error::Result<()> {
        if self.state != OrchestratorState::Ready {
            return Err(PipelineError::Protocol(
                "health_check() requires Ready state (call init() then establish_data_channels() first)".into(),
            ));
        }
        if self.tainted {
            return Err(PipelineError::Tainted);
        }

        let timeout = self.config.health_check_timeout;
        match tokio::time::timeout(timeout, self.health_check_inner()).await {
            Ok(result) => result,
            Err(_) => {
                warn!("health check timed out, tainting pipeline");
                self.tainted = true;
                Err(PipelineError::Timeout("health check timed out".into()))
            }
        }
    }

    async fn health_check_inner(&mut self) -> crate::error::Result<()> {
        let seq = rand_request_id();
        let max_bytes = self.config.max_control_message_bytes;

        for stage in &mut self.stages {
            stage
                .control
                .send(OrchestratorMsg::Ping { seq }.to_bytes()?)
                .await
                .map_err(PipelineError::Transport)?;
        }

        // Tolerant reader: skip stale Pongs (wrong seq), stale RequestDone/RequestError.
        for stage in &mut self.stages {
            loop {
                let msg = recv_stage_msg(&mut stage.control, max_bytes).await?;
                match msg {
                    StageMsg::Pong { seq: s } if s == seq => {
                        debug!(stage = stage.stage_idx, "health check OK");
                        break;
                    }
                    StageMsg::Pong { seq: stale_seq } => {
                        debug!(
                            stage = stage.stage_idx,
                            stale_seq,
                            expected_seq = seq,
                            "skipping stale Pong"
                        );
                        continue;
                    }
                    StageMsg::RequestDone { request_id } => {
                        debug!(
                            stage = stage.stage_idx,
                            request_id, "skipping stale RequestDone during health check"
                        );
                        continue;
                    }
                    StageMsg::RequestError {
                        request_id,
                        error: _,
                    } => {
                        debug!(
                            stage = stage.stage_idx,
                            request_id, "skipping stale RequestError during health check"
                        );
                        continue;
                    }
                    other => {
                        return Err(PipelineError::StageFailed {
                            stage_idx: stage.stage_idx,
                            reason: format!("expected Pong, got {other:?}"),
                        });
                    }
                }
            }
        }

        for (i, relay) in self.relay_handles.iter().enumerate() {
            if relay.is_finished() {
                warn!(relay = i, "relay link has terminated");
            }
        }

        Ok(())
    }

    /// Gracefully shut down all stages.
    pub async fn shutdown(&mut self) -> crate::error::Result<()> {
        info!("orchestrator: shutting down pipeline");

        for stage in &mut self.stages {
            stage
                .control
                .send(OrchestratorMsg::Shutdown.to_bytes()?)
                .await
                .map_err(PipelineError::Transport)?;
        }

        let shutdown_timeout = self.config.shutdown_timeout;
        let max_bytes = self.config.max_control_message_bytes;
        for stage in &mut self.stages {
            let result = tokio::time::timeout(
                shutdown_timeout,
                recv_stage_msg(&mut stage.control, max_bytes),
            )
            .await;
            match result {
                Ok(Ok(StageMsg::ShuttingDown { stage_idx })) if stage_idx == stage.stage_idx => {
                    info!(stage = stage_idx, "stage shut down");
                }
                Ok(Ok(StageMsg::ShuttingDown { stage_idx })) => {
                    warn!(
                        stage = stage.stage_idx,
                        reported = stage_idx,
                        "ShuttingDown with wrong stage_idx"
                    );
                }
                Ok(Ok(other)) => {
                    return Err(PipelineError::Protocol(format!(
                        "expected ShuttingDown from stage {}, got {other:?}",
                        stage.stage_idx
                    )));
                }
                Ok(Err(e)) => {
                    return Err(e);
                }
                Err(_) => {
                    return Err(PipelineError::Timeout(format!(
                        "stage {} did not acknowledge shutdown within {:?}",
                        stage.stage_idx, shutdown_timeout
                    )));
                }
            }
        }

        for relay in &self.relay_handles {
            relay.abort();
        }

        info!("orchestrator: shutdown complete");
        Ok(())
    }
}

/// Receive all output tensors (all micro-batches) from the data_out channel.
///
/// `owed` is counted down as each output is complete, so that it is right even
/// when this future is dropped half-way: an output of which only a part was
/// read still counts as owed.
async fn receive_all_outputs<T: AsyncRead + AsyncWrite + Unpin + Send>(
    data_out: &mut SecureChannel<T>,
    num_micro_batches: u32,
    owed: &mut u32,
) -> crate::error::Result<Vec<Vec<OwnedTensor>>> {
    let mut outputs = Vec::with_capacity(num_micro_batches as usize);
    for mb in 0..num_micro_batches {
        debug!(micro_batch = mb, "orchestrator: receiving output");
        let tensors = recv_output_tensors(data_out).await?;
        *owed = owed.saturating_sub(1);
        outputs.push(tensors);
    }
    Ok(outputs)
}

/// Receive a stage message from a control channel with size and version checks.
async fn recv_stage_msg<T: AsyncRead + AsyncWrite + Unpin + Send>(
    channel: &mut SecureChannel<T>,
    max_bytes: usize,
) -> crate::error::Result<StageMsg> {
    let msg = channel.recv().await.map_err(PipelineError::Transport)?;
    match msg {
        Message::Data(data) => StageMsg::from_bytes_checked(&data, max_bytes),
        Message::Shutdown => Err(PipelineError::Shutdown),
        other => Err(PipelineError::Protocol(format!(
            "expected Data on control channel, got {other:?}"
        ))),
    }
}

/// Receive a stage message, skipping stale Pongs and RequestDone/RequestError
/// for other request IDs. Returns the first message matching `expected_request_id`
/// (if Some) or any non-stale message.
async fn recv_stage_msg_tolerant<T: AsyncRead + AsyncWrite + Unpin + Send>(
    channel: &mut SecureChannel<T>,
    expected_request_id: Option<u64>,
    max_bytes: usize,
) -> crate::error::Result<StageMsg> {
    loop {
        let msg = recv_stage_msg(channel, max_bytes).await?;
        match &msg {
            // Skip stale Pongs from previous health checks.
            StageMsg::Pong { seq } => {
                debug!(seq, "tolerant reader: skipping stale Pong");
                continue;
            }
            // Skip RequestDone/RequestError for other request IDs.
            StageMsg::RequestDone { request_id } => {
                if let Some(expected) = expected_request_id {
                    if *request_id != expected {
                        debug!(request_id, "tolerant reader: skipping stale RequestDone");
                        continue;
                    }
                }
                return Ok(msg);
            }
            StageMsg::RequestError { request_id, .. } => {
                if let Some(expected) = expected_request_id {
                    if *request_id != expected {
                        debug!(request_id, "tolerant reader: skipping stale RequestError");
                        continue;
                    }
                }
                return Ok(msg);
            }
            _ => return Ok(msg),
        }
    }
}

/// How a stage ended a request, as its control channel tells it.
enum RequestEnd {
    /// The stage ran every step of the request: it read all of its input and
    /// sent all of its output.
    Done,
    /// The stage gave up on the request. Part of its input may be unread.
    Failed,
}

/// Read from a control channel until we see RequestDone or RequestError for the
/// given request_id, and say which of the two it was. Skips stale Pongs and
/// messages for other requests.
async fn drain_control_until_request_complete<T: AsyncRead + AsyncWrite + Unpin + Send>(
    channel: &mut SecureChannel<T>,
    expected_request_id: u64,
    max_bytes: usize,
) -> crate::error::Result<RequestEnd> {
    loop {
        let msg = recv_stage_msg(channel, max_bytes).await?;
        match msg {
            StageMsg::RequestDone { request_id } if request_id == expected_request_id => {
                return Ok(RequestEnd::Done);
            }
            StageMsg::RequestError { request_id, .. } if request_id == expected_request_id => {
                return Ok(RequestEnd::Failed);
            }
            StageMsg::Pong { .. }
            | StageMsg::RequestDone { .. }
            | StageMsg::RequestError { .. } => {
                debug!(?msg, "drain_control: skipping stale message");
                continue;
            }
            other => {
                warn!(?other, "drain_control: unexpected message");
                continue;
            }
        }
    }
}

/// Receive tensors from data_out until END sentinel.
/// Returns `PipelineError::StageFailed` if an error sentinel is received.
/// Note: the error sentinel does not carry a stage index, so `stage_idx` is
/// set to `usize::MAX` as a sentinel value indicating "unknown origin."
async fn recv_output_tensors<T: AsyncRead + AsyncWrite + Unpin + Send>(
    channel: &mut SecureChannel<T>,
) -> crate::error::Result<Vec<OwnedTensor>> {
    let mut tensors = Vec::new();
    loop {
        let msg = channel.recv().await.map_err(PipelineError::Transport)?;
        match msg {
            Message::Tensor(t) => tensors.push(t),
            Message::Data(data) if data.as_ref() == b"END" => break,
            Message::Data(data) if data.as_ref() == ERROR_SENTINEL => {
                return Err(PipelineError::StageFailed {
                    stage_idx: usize::MAX,
                    reason: "stage reported error on data channel".into(),
                });
            }
            Message::Shutdown => return Err(PipelineError::Shutdown),
            other => {
                return Err(PipelineError::Protocol(format!(
                    "unexpected message on data_out: {other:?}"
                )));
            }
        }
    }
    Ok(tensors)
}

/// Generate a unique request ID using an atomic counter seeded with the current
/// random value.
///
/// This avoids both the first-call initialization race and the predictability
/// of timestamp-derived IDs while still providing a cheap monotonic counter
/// within the current process.
fn rand_request_id() -> u64 {
    use rand::rngs::SysRng;
    use rand::TryRng;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;

    static COUNTER: OnceLock<AtomicU64> = OnceLock::new();

    let counter = COUNTER.get_or_init(|| {
        let seed = SysRng
            .try_next_u64()
            .expect("operating system entropy source unavailable");
        AtomicU64::new(seed)
    });

    counter.fetch_add(1, Ordering::Relaxed)
}
