//! A request must never be answered with the data of an earlier request.
//!
//! The data channels carry no request number. So whenever a request may have
//! left something behind on them, the orchestrator has to refuse the next one.
#![cfg(feature = "mock")]

use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use confidential_ml_transport::{DType, MockProvider, MockVerifier, OwnedTensor};
use tokio::io::{AsyncRead, AsyncWrite, DuplexStream, ReadBuf};

use confidential_ml_pipeline::{
    ActivationDType, ActivationSpec, ForwardOutput, InferenceResult, Orchestrator,
    OrchestratorConfig, PipelineError, PortSpec, RequestId, ShardManifest, StageConfig,
    StageEndpoint, StageError, StageExecutor, StageRuntime, StageSpec,
};

/// Gives back what it gets, after `delay`. Fails on the calls whose number
/// (counted from 0) is in `fail_on`.
struct Echo {
    calls: AtomicUsize,
    fail_on: Vec<usize>,
    delay: Duration,
}

impl Echo {
    fn new(fail_on: &[usize], delay: Duration) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            fail_on: fail_on.to_vec(),
            delay,
        }
    }
}

#[async_trait]
impl StageExecutor for Echo {
    async fn init(&mut self, _stage_spec: &StageSpec) -> Result<(), StageError> {
        Ok(())
    }

    async fn forward(
        &self,
        request_id: RequestId,
        micro_batch: u32,
        inputs: Vec<OwnedTensor>,
    ) -> Result<ForwardOutput, StageError> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(self.delay).await;
        if self.fail_on.contains(&call) {
            return Err(StageError::ForwardFailed {
                request_id,
                micro_batch,
                reason: "intentional test failure".into(),
            });
        }
        Ok(ForwardOutput { tensors: inputs })
    }
}

/// A stream whose incoming side can be held back and let go again, the way
/// whoever carries the data between the stages and the orchestrator can.
struct Held {
    inner: DuplexStream,
    gate: Arc<Gate>,
}

#[derive(Default)]
struct Gate {
    closed: AtomicBool,
    waker: Mutex<Option<Waker>>,
}

impl Gate {
    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
    }

    fn open(&self) {
        self.closed.store(false, Ordering::SeqCst);
        if let Some(waker) = self.waker.lock().unwrap().take() {
            waker.wake();
        }
    }
}

impl AsyncRead for Held {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        if self.gate.closed.load(Ordering::SeqCst) {
            *self.gate.waker.lock().unwrap() = Some(cx.waker().clone());
            // The gate may have opened between the check and the registration.
            if self.gate.closed.load(Ordering::SeqCst) {
                return Poll::Pending;
            }
        }
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl AsyncWrite for Held {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

fn manifest(num_stages: usize) -> ShardManifest {
    let stages = (0..num_stages)
        .map(|i| StageSpec {
            stage_idx: i,
            layer_start: i * 4,
            layer_end: (i + 1) * 4,
            weight_hashes: vec![],
            require_weight_hashes: false,
            expected_measurements: BTreeMap::new(),
            endpoint: StageEndpoint {
                control: PortSpec::Tcp {
                    addr: format!("127.0.0.1:{}", 9100 + i * 10),
                },
                data_in: PortSpec::Tcp {
                    addr: format!("127.0.0.1:{}", 9101 + i * 10),
                },
                data_out: PortSpec::Tcp {
                    addr: format!("127.0.0.1:{}", 9102 + i * 10),
                },
            },
        })
        .collect();

    ShardManifest {
        model_name: "test-model".into(),
        model_version: "1.0".into(),
        total_layers: num_stages * 4,
        stages,
        activation_spec: ActivationSpec {
            dtype: ActivationDType::F32,
            hidden_dim: 4,
            max_seq_len: 16,
        },
    }
}

/// A pipeline of echoing stages. The returned gate holds back what the last
/// stage sends to the orchestrator on the data channel.
async fn pipeline(executors: Vec<Echo>) -> (Orchestrator<Held>, Arc<Gate>) {
    let (orch, gate, _reports) = pipeline_with_report_gates(executors).await;
    (orch, gate)
}

/// The same, and one more gate per stage: it holds back what that stage sends
/// to the orchestrator on its control channel, such as its report that a
/// request is done.
async fn pipeline_with_report_gates(
    executors: Vec<Echo>,
) -> (Orchestrator<Held>, Arc<Gate>, Vec<Arc<Gate>>) {
    let num_stages = executors.len();
    let held = |inner: DuplexStream| Held {
        inner,
        gate: Arc::new(Gate::default()),
    };

    let mut orch_controls = Vec::new();
    let mut report_gates = Vec::new();
    let (orch_data_in, mut next_data_in) = tokio::io::duplex(65536);
    let mut orch_data_out = None;

    for (idx, executor) in executors.into_iter().enumerate() {
        let (orch_ctrl, stage_ctrl) = tokio::io::duplex(65536);
        let orch_ctrl = held(orch_ctrl);
        report_gates.push(orch_ctrl.gate.clone());
        orch_controls.push(orch_ctrl);
        let (stage_data_out, downstream) = tokio::io::duplex(65536);
        let stage_data_in = std::mem::replace(&mut next_data_in, downstream);
        tokio::spawn(async move {
            let provider = MockProvider::new();
            let verifier = MockVerifier::new();
            let mut runtime = StageRuntime::new(executor, StageConfig::development());
            let _ = runtime
                .run(
                    stage_ctrl,
                    stage_data_in,
                    stage_data_out,
                    &provider,
                    &verifier,
                )
                .await;
        });
        if idx + 1 == num_stages {
            orch_data_out = Some(std::mem::replace(&mut next_data_in, tokio::io::duplex(1).0));
        }
    }

    let data_out = held(orch_data_out.expect("at least one stage"));
    let gate = data_out.gate.clone();

    let provider = MockProvider::new();
    let verifier = MockVerifier::new();
    let mut orch =
        Orchestrator::new(OrchestratorConfig::development(), manifest(num_stages)).unwrap();
    orch.init(orch_controls, &provider, &verifier)
        .await
        .unwrap();
    orch.establish_data_channels(held(orch_data_in), data_out, vec![], &provider, &verifier)
        .await
        .unwrap();
    (orch, gate, report_gates)
}

/// One micro-batch that carries the given word.
fn word(w: &str) -> Vec<OwnedTensor> {
    let mut data = w.as_bytes().to_vec();
    data.resize(16, b'.');
    vec![OwnedTensor {
        name: "input".into(),
        dtype: DType::F32,
        shape: vec![1, 4],
        data: Bytes::from(data),
    }]
}

/// The words of a result, one per micro-batch.
fn words(result: &InferenceResult) -> Vec<String> {
    result
        .outputs
        .iter()
        .map(|micro_batch| {
            String::from_utf8_lossy(&micro_batch[0].data)
                .trim_end_matches('.')
                .to_string()
        })
        .collect()
}

/// Whatever the caller sends next must come back as its own answer or not at all.
async fn assert_refuses_further_requests(orch: &mut Orchestrator<Held>) {
    assert!(orch.is_tainted(), "the pipeline must be marked tainted");
    for next in ["C", "D"] {
        let result = orch.infer(vec![word(next)], 16).await;
        assert!(
            matches!(result, Err(PipelineError::Tainted)),
            "sent {next}, expected Tainted, got {:?}",
            result.as_ref().map(words)
        );
    }
    let health = orch.health_check().await;
    assert!(
        matches!(health, Err(PipelineError::Tainted)),
        "expected Tainted from health_check, got {health:?}"
    );
}

/// Requests that end well leave the pipeline usable, with several micro-batches too.
#[tokio::test]
async fn requests_that_end_well_are_answered_with_their_own_data() {
    let (mut orch, _gate) = pipeline(vec![Echo::new(&[], Duration::ZERO)]).await;

    let first = orch.infer(vec![word("A"), word("B")], 16).await.unwrap();
    assert_eq!(words(&first), ["A", "B"]);
    assert!(!orch.is_tainted());

    let second = orch.infer(vec![word("C")], 16).await.unwrap();
    assert_eq!(words(&second), ["C"]);
    assert!(!orch.is_tainted());

    orch.shutdown().await.unwrap();
}

/// A stage fails on the first of two micro-batches. The input of the second one
/// stays unread in front of that stage; the next request would be computed from it.
#[tokio::test]
async fn after_a_failed_request_the_pipeline_is_not_used_again() {
    let (mut orch, _gate) = pipeline(vec![Echo::new(&[0], Duration::ZERO)]).await;

    let first = orch.infer(vec![word("A"), word("B")], 16).await;
    assert!(
        matches!(first, Err(PipelineError::RequestFailed { .. })),
        "expected RequestFailed, got {:?}",
        first.as_ref().map(words)
    );

    assert_refuses_further_requests(&mut orch).await;
    orch.shutdown().await.unwrap();
}

/// The same with two stages, where the second one fails: the first stage goes
/// on and sends its second output to a stage that no longer reads it.
#[tokio::test]
async fn after_a_failed_request_in_a_later_stage_the_pipeline_is_not_used_again() {
    let (mut orch, _gate) = pipeline(vec![
        Echo::new(&[], Duration::ZERO),
        Echo::new(&[0], Duration::ZERO),
    ])
    .await;

    let first = orch.infer(vec![word("A"), word("B")], 16).await;
    assert!(
        matches!(first, Err(PipelineError::RequestFailed { .. })),
        "expected RequestFailed, got {:?}",
        first.as_ref().map(words)
    );

    assert_refuses_further_requests(&mut orch).await;
}

/// The orchestrator cannot tell which failures leave input behind, so a failed
/// request with a single micro-batch ends the pipeline's use as well.
#[tokio::test]
async fn a_failed_request_with_one_micro_batch_ends_the_use_too() {
    let (mut orch, _gate) = pipeline(vec![Echo::new(&[0], Duration::ZERO)]).await;

    let first = orch.infer(vec![word("A")], 16).await;
    assert!(matches!(first, Err(PipelineError::RequestFailed { .. })));

    assert_refuses_further_requests(&mut orch).await;
    orch.shutdown().await.unwrap();
}

/// The caller gives up on a call: its future is dropped while the stage is
/// still working. The stage finishes and sends an output that nobody asked
/// for any more; the next request would get it.
#[tokio::test]
async fn after_a_call_that_the_caller_gave_up_the_pipeline_is_not_used_again() {
    let (mut orch, _gate) = pipeline(vec![Echo::new(&[], Duration::from_millis(300))]).await;

    let first =
        tokio::time::timeout(Duration::from_millis(100), orch.infer(vec![word("A")], 16)).await;
    assert!(first.is_err(), "the caller's own time limit ends the call");

    // Give the stage time to finish the request and send its output.
    tokio::time::sleep(Duration::from_millis(600)).await;

    assert_refuses_further_requests(&mut orch).await;
}

/// The time limit of `infer` passes while a stage fails: the clean-up sees the
/// stage report an error, which says nothing about the input it left unread.
#[tokio::test]
async fn a_timeout_with_a_failing_stage_leaves_the_pipeline_tainted() {
    let (mut orch, _gate) = pipeline(vec![Echo::new(&[0], Duration::from_millis(300))]).await;
    orch.set_infer_timeout(Duration::from_millis(100));

    let first = orch.infer(vec![word("A"), word("B")], 16).await;
    assert!(
        matches!(first, Err(PipelineError::Timeout(_))),
        "expected Timeout, got {:?}",
        first.as_ref().map(words)
    );

    orch.set_infer_timeout(Duration::from_secs(10));
    assert_refuses_further_requests(&mut orch).await;
}

/// Whoever carries the data holds the output back until the clean-up after a
/// timeout is over, and lets it go afterwards. The stage reports the request
/// done in time and the data channel is quiet, but an output is still owed.
#[tokio::test]
async fn a_timeout_whose_output_is_held_back_leaves_the_pipeline_tainted() {
    let (mut orch, gate) = pipeline(vec![Echo::new(&[], Duration::from_millis(20))]).await;

    gate.close();
    orch.set_infer_timeout(Duration::from_millis(100));
    let first = orch.infer(vec![word("A")], 16).await;
    assert!(
        matches!(first, Err(PipelineError::Timeout(_))),
        "expected Timeout, got {:?}",
        first.as_ref().map(words)
    );
    gate.open();

    orch.set_infer_timeout(Duration::from_secs(10));
    assert_refuses_further_requests(&mut orch).await;
}

/// A timeout in the middle of the outputs, with stages that then finish: the
/// clean-up reads exactly the outputs that were still owed, and the next
/// request is answered with its own data.
#[tokio::test]
async fn a_timeout_whose_stages_finish_leaves_the_pipeline_usable() {
    let (mut orch, _gate) = pipeline(vec![Echo::new(&[], Duration::from_millis(150))]).await;

    // Three micro-batches take about 450 ms; the limit passes after the first output.
    orch.set_infer_timeout(Duration::from_millis(250));
    let first = orch.infer(vec![word("A"), word("B"), word("C")], 16).await;
    assert!(
        matches!(first, Err(PipelineError::Timeout(_))),
        "expected Timeout, got {:?}",
        first.as_ref().map(words)
    );
    assert!(
        !orch.is_tainted(),
        "every stage finished and every owed output was read"
    );

    orch.set_infer_timeout(Duration::from_secs(10));
    let second = orch.infer(vec![word("D"), word("E")], 16).await.unwrap();
    assert_eq!(words(&second), ["D", "E"]);

    orch.shutdown().await.unwrap();
}

/// Two stages, and a request whose time limit passes when its output has been
/// read and the first stage has reported it done, while the report of the
/// second stage is still on its way. The clean-up has to wait for that report
/// only: the first one was read already and is not sent again.
///
/// Time is the test's own (`start_paused`), so the order of events is fixed:
/// time limit at 100 ms, the held-back report let go at 180 ms, and the
/// clean-up waits up to 5 s for a stage.
#[tokio::test(start_paused = true)]
async fn a_timeout_between_the_reports_of_two_stages_leaves_the_pipeline_usable() {
    let (mut orch, _gate, reports) = pipeline_with_report_gates(vec![
        Echo::new(&[], Duration::ZERO),
        Echo::new(&[], Duration::ZERO),
    ])
    .await;

    reports[1].close();
    let late = reports[1].clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(180)).await;
        late.open();
    });

    orch.set_infer_timeout(Duration::from_millis(100));
    let begun = tokio::time::Instant::now();
    let first = orch.infer(vec![word("A")], 16).await;
    assert!(
        matches!(first, Err(PipelineError::Timeout(_))),
        "expected Timeout, got {:?}",
        first.as_ref().map(words)
    );
    assert!(
        !orch.is_tainted(),
        "both stages reported the request done and its output was read"
    );
    // The clean-up ended when the late report came (plus the quiet period on
    // the data channel), not when its patience with a stage ran out.
    assert!(
        begun.elapsed() < Duration::from_secs(1),
        "the clean-up took {:?}",
        begun.elapsed()
    );

    orch.set_infer_timeout(Duration::from_secs(10));
    let second = orch.infer(vec![word("B")], 16).await.unwrap();
    assert_eq!(words(&second), ["B"]);

    orch.shutdown().await.unwrap();
}

/// The same timeout, but the report of the second stage does not come while
/// the clean-up waits. A report that was read earlier says nothing about the
/// other stage, so the pipeline is not used again.
#[tokio::test(start_paused = true)]
async fn a_timeout_after_which_the_last_report_never_comes_leaves_the_pipeline_tainted() {
    let (mut orch, _gate, reports) = pipeline_with_report_gates(vec![
        Echo::new(&[], Duration::ZERO),
        Echo::new(&[], Duration::ZERO),
    ])
    .await;

    reports[1].close();
    orch.set_infer_timeout(Duration::from_millis(100));
    let first = orch.infer(vec![word("A")], 16).await;
    assert!(
        matches!(first, Err(PipelineError::Timeout(_))),
        "expected Timeout, got {:?}",
        first.as_ref().map(words)
    );
    reports[1].open();

    orch.set_infer_timeout(Duration::from_secs(10));
    assert_refuses_further_requests(&mut orch).await;
}

/// The reports of one request do not count for the next. The first request
/// ends as in the test above with both reports read, one of them by the
/// clean-up. The second request then loses the report of its second stage for
/// good, and its clean-up has to notice that.
#[tokio::test(start_paused = true)]
async fn the_reports_of_an_earlier_request_do_not_count_for_the_next_one() {
    let (mut orch, _gate, reports) = pipeline_with_report_gates(vec![
        Echo::new(&[], Duration::ZERO),
        Echo::new(&[], Duration::ZERO),
    ])
    .await;

    reports[1].close();
    let late = reports[1].clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(180)).await;
        late.open();
    });
    orch.set_infer_timeout(Duration::from_millis(100));
    let first = orch.infer(vec![word("A")], 16).await;
    assert!(matches!(first, Err(PipelineError::Timeout(_))));
    assert!(!orch.is_tainted());

    // Both gates are held now: the clean-up of the second request must wait
    // for the first stage as well, and gets neither report.
    reports[0].close();
    reports[1].close();
    let second = orch.infer(vec![word("B")], 16).await;
    assert!(
        matches!(second, Err(PipelineError::Timeout(_))),
        "expected Timeout, got {:?}",
        second.as_ref().map(words)
    );
    reports[0].open();
    reports[1].open();

    orch.set_infer_timeout(Duration::from_secs(10));
    assert_refuses_further_requests(&mut orch).await;
}

/// A call that is refused before anything is sent does not end the pipeline's use.
#[tokio::test]
async fn a_call_refused_before_anything_is_sent_does_not_taint() {
    let (mut orch, _gate) = pipeline(vec![Echo::new(&[], Duration::ZERO)]).await;

    // max_seq_len of the manifest is 16.
    let refused = orch.infer(vec![word("A")], 17).await;
    assert!(
        matches!(refused, Err(PipelineError::Protocol(_))),
        "expected Protocol, got {:?}",
        refused.as_ref().map(words)
    );
    assert!(!orch.is_tainted());

    let empty = orch.infer(vec![], 16).await.unwrap();
    assert!(empty.outputs.is_empty());
    assert!(!orch.is_tainted());

    let next = orch.infer(vec![word("B")], 16).await.unwrap();
    assert_eq!(words(&next), ["B"]);

    orch.shutdown().await.unwrap();
}
