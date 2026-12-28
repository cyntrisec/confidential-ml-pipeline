//! A stage that takes its upstream connection from a port open to a network
//! gets connections that are not the upstream stage: health checks, probes,
//! scanners. It has to be able to turn them away and still serve its pipeline.
#![cfg(feature = "mock")]

use std::collections::BTreeMap;

use async_trait::async_trait;
use bytes::Bytes;
use confidential_ml_transport::{DType, MockProvider, MockVerifier, OwnedTensor};
use tokio::io::AsyncWriteExt;

use confidential_ml_pipeline::{
    ActivationDType, ActivationSpec, ForwardOutput, Orchestrator, OrchestratorConfig,
    PipelineError, PortSpec, RequestId, ShardManifest, StageConfig, StageEndpoint, StageError,
    StageExecutor, StageRuntime, StageSpec,
};

/// Gives back what it gets.
struct Echo;

#[async_trait]
impl StageExecutor for Echo {
    async fn init(&mut self, _stage_spec: &StageSpec) -> Result<(), StageError> {
        Ok(())
    }

    async fn forward(
        &self,
        _request_id: RequestId,
        _micro_batch: u32,
        inputs: Vec<OwnedTensor>,
    ) -> Result<ForwardOutput, StageError> {
        Ok(ForwardOutput { tensors: inputs })
    }
}

fn one_stage_manifest() -> ShardManifest {
    let port = |number: u16| PortSpec::Tcp {
        addr: format!("127.0.0.1:{number}"),
    };
    ShardManifest {
        model_name: "test-model".into(),
        model_version: "1.0".into(),
        total_layers: 4,
        stages: vec![StageSpec {
            stage_idx: 0,
            layer_start: 0,
            layer_end: 4,
            weight_hashes: vec![],
            require_weight_hashes: false,
            expected_measurements: BTreeMap::new(),
            endpoint: StageEndpoint {
                control: port(9100),
                data_in: port(9101),
                data_out: port(9102),
            },
        }],
        activation_spec: ActivationSpec {
            dtype: ActivationDType::F32,
            hidden_dim: 4,
            max_seq_len: 16,
        },
    }
}

/// Two connections come in on the upstream port before the upstream itself:
/// one that hangs up at once, and one that sends something that is no
/// handshake and stays connected. The stage turns both away with
/// `establish_data_in`, keeps its control channel, and then serves a request
/// on the third connection.
#[tokio::test]
async fn a_stage_turns_away_connections_that_are_not_its_upstream() {
    let (orch_ctrl, stage_ctrl) = tokio::io::duplex(65536);
    let (orch_data_in, stage_data_in) = tokio::io::duplex(65536);
    let (stage_data_out, orch_data_out) = tokio::io::duplex(65536);

    let (hangs_up, gone) = tokio::io::duplex(1024);
    drop(gone);
    let (says_something_else, mut other_end) = tokio::io::duplex(1024);
    other_end
        .write_all(b"GET /healthz HTTP/1.1\r\nHost: stage\r\nUser-Agent: probe\r\n\r\n")
        .await
        .unwrap();

    let stage = tokio::spawn(async move {
        let provider = MockProvider::new();
        let verifier = MockVerifier::new();
        let mut runtime = StageRuntime::new(Echo, StageConfig::development());
        let control = runtime
            .run_control_phase(stage_ctrl, &provider, &verifier)
            .await?
            .control;

        let mut turned_away = 0;
        let mut upstream = None;
        for incoming in [hangs_up, says_something_else, stage_data_in] {
            match runtime
                .establish_data_in(incoming, &provider, &verifier)
                .await
            {
                Ok(channel) => {
                    upstream = Some(channel);
                    break;
                }
                Err(PipelineError::Transport(_)) => turned_away += 1,
                Err(other) => return Err(other),
            }
        }
        assert_eq!(turned_away, 2, "both other connections fail as transport");

        runtime
            .run_data_phase_established(
                control,
                upstream.expect("the third connection is the upstream"),
                stage_data_out,
                &provider,
                &verifier,
            )
            .await
    });

    let provider = MockProvider::new();
    let verifier = MockVerifier::new();
    let mut orch =
        Orchestrator::new(OrchestratorConfig::development(), one_stage_manifest()).unwrap();
    orch.init(vec![orch_ctrl], &provider, &verifier)
        .await
        .unwrap();
    orch.establish_data_channels(orch_data_in, orch_data_out, vec![], &provider, &verifier)
        .await
        .unwrap();

    let sent = OwnedTensor {
        name: "input".into(),
        dtype: DType::F32,
        shape: vec![1, 4],
        data: Bytes::from_static(b"after the probes"),
    };
    let result = orch.infer(vec![vec![sent.clone()]], 16).await.unwrap();
    assert_eq!(result.outputs.len(), 1);
    assert_eq!(result.outputs[0][0].data, sent.data);

    orch.shutdown().await.unwrap();
    stage
        .await
        .unwrap()
        .expect("the stage ends in order after the shutdown");
    drop(other_end);
}

/// `run_data_phase` itself tries the upstream connection once, as before: a
/// connection that is not the upstream ends the phase with a transport error.
#[tokio::test]
async fn run_data_phase_still_tries_its_upstream_connection_once() {
    let (orch_ctrl, stage_ctrl) = tokio::io::duplex(65536);
    let (stage_data_out, _orch_data_out) = tokio::io::duplex(65536);
    let (hangs_up, gone) = tokio::io::duplex(1024);
    drop(gone);

    let stage = tokio::spawn(async move {
        let provider = MockProvider::new();
        let verifier = MockVerifier::new();
        let mut runtime = StageRuntime::new(Echo, StageConfig::development());
        let control = runtime
            .run_control_phase(stage_ctrl, &provider, &verifier)
            .await?
            .control;
        runtime
            .run_data_phase(control, hangs_up, stage_data_out, &provider, &verifier)
            .await
    });

    let provider = MockProvider::new();
    let verifier = MockVerifier::new();
    let mut orch =
        Orchestrator::new(OrchestratorConfig::development(), one_stage_manifest()).unwrap();
    orch.init(vec![orch_ctrl], &provider, &verifier)
        .await
        .unwrap();
    orch.send_establish_data_channels().await.unwrap();

    let ended = stage.await.unwrap();
    assert!(
        matches!(ended, Err(PipelineError::Transport(_))),
        "expected a transport error, got {ended:?}"
    );
}
