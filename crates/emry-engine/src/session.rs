//! The run engine: [`Engine::start`] assembles the ring, bus, anomaly detection,
//! and JSONL persistence into a single live run and hands back a [`RunHandle`].
//!
//! ```text
//! training thread          worker thread
//! ──────────────           ─────────────
//! handle.emit()  ─ring─►    drain → events.jsonl + metrics.jsonl
//!                           drain → publish to EventBus (observers)
//!                           drain → anomaly detect → Event::Alert
//! ```
//!
//! The fast path ([`RunHandle::emit`]) takes already-registered
//! [`MetricId`](emry_core::MetricId)s and only pushes to the lock-free ring, so
//! it never locks or blocks the training thread. Name resolution for
//! `metrics.jsonl` and the slow [`RunHandle::emit_dynamic`] path use a shared
//! registry behind a mutex, off the hot path.
//!
//! The EMA/Welford/throughput processors exist as building blocks but are not
//! wired into the session yet — routing their `DerivedMetric`s to observers is
//! EMRY-022 (TUI `UiState`). The anomaly detector is wired in because its output
//! ([`Event::Alert`]) has a home in the event stream.

use crate::anomaly::AnomalyDetector;
use crate::processor::{DerivedMetric, Processor};
use crate::stats::Ema;
use crate::throughput::Throughput;
use emry_core::{
    event_ring, DeployMode, EmryError, Event, EventBus, EventConsumer, EventProducer, FinishReason,
    MetricId, MetricRecord, MetricRegistry, Phase, RunMeta,
};
use emry_store::{JsonlSink, RunMetaFile, Summary, CONFIG_FILE, RUN_META_FILE, SUMMARY_FILE};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// How long the worker sleeps when the ring is momentarily empty.
const POLL_INTERVAL: Duration = Duration::from_micros(200);

/// Configuration for a run, passed to [`Engine::start`].
#[derive(Debug, Clone)]
pub struct RunConfig {
    /// Human-readable project / experiment name.
    pub project: String,
    /// Directory to write `events.jsonl` / `metrics.jsonl` into (must exist).
    pub run_dir: PathBuf,
    /// Metric names to register up front for the fast path.
    pub metric_names: Vec<String>,
    /// Hyperparameters / run configuration, persisted in the `RunStarted` event.
    pub config: serde_json::Value,
    /// Total step count, if known (for downstream ETA).
    pub total_steps: Option<u64>,
    /// Whether to watch every registered metric for NaN/Inf and spikes.
    pub detect_anomalies: bool,
    /// EMA smoothing factor; `Some(alpha)` adds a `{name}_ema` series per metric.
    pub smoothing: Option<f64>,
    /// Whether to derive `steps_per_sec` (and `eta_secs` when `total_steps` is
    /// known) from step timing.
    pub track_throughput: bool,
    /// Deploy mode in effect, recorded in `run.meta`.
    pub mode: DeployMode,
}

impl RunConfig {
    /// Minimal config: a project name and an existing run directory.
    #[must_use]
    pub fn new(project: impl Into<String>, run_dir: impl Into<PathBuf>) -> Self {
        Self {
            project: project.into(),
            run_dir: run_dir.into(),
            metric_names: Vec::new(),
            config: serde_json::Value::Null,
            total_steps: None,
            detect_anomalies: true,
            smoothing: Some(0.1),
            track_throughput: true,
            mode: DeployMode::detect(None),
        }
    }
}

/// Entry point: starts runs.
#[derive(Debug, Default)]
pub struct Engine;

impl Engine {
    /// Starts a run: registers metrics, opens the JSONL logs, spawns the worker
    /// thread, and emits the opening `RunStarted` event.
    ///
    /// # Errors
    ///
    /// Returns [`EmryError::Io`] if the run directory's JSONL files cannot be
    /// opened.
    pub fn start(config: RunConfig) -> Result<RunHandle, EmryError> {
        let RunConfig {
            project,
            run_dir,
            metric_names,
            config: hyper_config,
            total_steps,
            detect_anomalies,
            smoothing,
            track_throughput,
            mode,
        } = config;

        let mut registry = MetricRegistry::new();
        let mut detectors = Vec::new();
        let mut smoothers = Vec::new();
        for name in &metric_names {
            let id = registry.register(name);
            if detect_anomalies {
                detectors.push((id, AnomalyDetector::new(id, capitalize(name))));
            }
            if let Some(alpha) = smoothing {
                smoothers.push((id, Ema::new(id, format!("{name}_ema"), alpha)));
            }
        }
        let first_values = if detectors.is_empty() && smoothers.is_empty() {
            Vec::new()
        } else {
            vec![None; registry.len()]
        };
        let registry = Arc::new(Mutex::new(registry));
        let throughput = track_throughput.then(|| Throughput::new(total_steps, 64));

        let sink = JsonlSink::spawn(&run_dir)?;
        let bus = Arc::new(EventBus::new());
        let (mut producer, consumer) = event_ring();
        let stop = Arc::new(AtomicBool::new(false));

        let start_time_secs = unix_secs_now();
        let run_id = uuid::Uuid::new_v4();

        // Metadata files (EMRY-016): run.meta + config.json at start.
        emry_store::write_json(
            &run_dir,
            RUN_META_FILE,
            &RunMetaFile {
                run_id,
                project: project.clone(),
                start_time_secs,
                mode: mode.to_string(),
            },
        )?;
        emry_store::write_json(&run_dir, CONFIG_FILE, &hyper_config)?;

        let meta = RunMeta {
            run_id,
            project: project.clone(),
            config: hyper_config,
            start_time_secs,
        };
        // Opening event; the worker persists and publishes it like any other.
        let _ = producer.push(Event::RunStarted(meta));

        // Broadcast the up-front metric name table so stream observers (bus /
        // sidecar socket — which carry MetricId, not names) can label metrics
        // without an out-of-band table. Late registrations announce themselves.
        let names = registry.lock().expect("registry poisoned").entries_from(0);
        if !names.is_empty() {
            let _ = producer.push(Event::MetricsRegistered { names });
        }

        let worker = Worker {
            consumer,
            bus: Arc::clone(&bus),
            sink,
            registry: Arc::clone(&registry),
            detectors,
            smoothers,
            throughput,
            first_values,
            stop: Arc::clone(&stop),
        };
        let handle = std::thread::spawn(move || worker.run());

        Ok(RunHandle {
            producer,
            bus,
            registry,
            project,
            run_dir,
            step: 0,
            epoch: 0,
            phase: Phase::Train,
            start: Instant::now(),
            run_id,
            worker: Some(handle),
            stop,
        })
    }
}

/// Handle held by the training thread to feed a live run.
pub struct RunHandle {
    producer: EventProducer,
    bus: Arc<EventBus>,
    registry: Arc<Mutex<MetricRegistry>>,
    project: String,
    run_dir: PathBuf,
    step: u64,
    epoch: u32,
    phase: Phase,
    start: Instant,
    run_id: uuid::Uuid,
    worker: Option<JoinHandle<Result<(), EmryError>>>,
    stop: Arc<AtomicBool>,
}

impl RunHandle {
    /// This run's unique identifier.
    #[must_use]
    pub fn run_id(&self) -> uuid::Uuid {
        self.run_id
    }

    /// The event bus, for attaching observers (TUI, web, …).
    #[must_use]
    pub fn bus(&self) -> &Arc<EventBus> {
        &self.bus
    }

    /// Registers (or looks up) a metric name, returning its [`MetricId`] for the
    /// fast [`RunHandle::emit`] path. A newly-registered name is announced on the
    /// stream as [`Event::MetricsRegistered`] so observers can label it. Slow
    /// path (takes the registry lock).
    pub fn register(&mut self, name: &str) -> MetricId {
        let (id, before) = {
            let mut reg = self.registry.lock().expect("registry poisoned");
            let before = reg.len();
            (reg.register(name), before)
        };
        self.announce_new_names(before);
        id
    }

    /// Pushes an [`Event::MetricsRegistered`] for any names registered at or
    /// after `before` (no-op if nothing new was added).
    fn announce_new_names(&mut self, before: usize) {
        let names = self
            .registry
            .lock()
            .expect("registry poisoned")
            .entries_from(before);
        if !names.is_empty() {
            let _ = self.producer.push(Event::MetricsRegistered { names });
        }
    }

    /// Fast path: emits pre-registered metric values for the current step, then
    /// advances the step. Never blocks; a full ring drops the batch and counts it.
    pub fn emit(&mut self, values: &[(MetricId, f64)]) {
        let event = Event::MetricsBatch {
            step: self.step,
            epoch: self.epoch,
            phase: self.phase,
            values: values.to_vec(),
        };
        let _ = self.producer.push(event);
        self.step += 1;
    }

    /// Slow path: emits metrics by name, registering any unseen names. Takes the
    /// registry lock; prefer [`RunHandle::emit`] on the hot path.
    pub fn emit_dynamic(&mut self, values: &HashMap<String, f64>) {
        let (resolved, before) = {
            let mut reg = self.registry.lock().expect("registry poisoned");
            let before = reg.len();
            let resolved: Vec<(MetricId, f64)> = values
                .iter()
                .map(|(name, value)| (reg.register(name), *value))
                .collect();
            (resolved, before)
        };
        self.announce_new_names(before);
        self.emit(&resolved);
    }

    /// Sets the current training phase and records the transition.
    pub fn set_phase(&mut self, phase: Phase) {
        self.phase = phase;
        let _ = self.producer.push(Event::PhaseChange(phase));
    }

    /// Sets the current epoch (stamped onto subsequent emitted metrics).
    pub fn set_epoch(&mut self, epoch: u32) {
        self.epoch = epoch;
    }

    /// Records that a checkpoint was written at `path` for `step` — surfaced as a
    /// marker on the dashboards. Never blocks (a full ring drops it).
    pub fn checkpoint(&mut self, path: impl Into<String>, step: u64) {
        let _ = self.producer.push(Event::Checkpoint {
            path: path.into(),
            step,
        });
    }

    /// Records that the run entered the named curriculum stage at `step` — a
    /// phase-segment boundary on the dashboards. Never blocks (a full ring
    /// drops it).
    pub fn stage_change(&mut self, name: impl Into<String>, step: u64) {
        let _ = self.producer.push(Event::StageChange {
            name: name.into(),
            step,
        });
    }

    /// Number of events dropped because the ring was full.
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.producer.dropped()
    }

    /// Finishes the run: emits `RunFinished`, drains and flushes all logs, and
    /// joins the worker.
    ///
    /// # Errors
    ///
    /// Returns any [`EmryError`] the worker hit while writing or flushing.
    ///
    /// # Panics
    ///
    /// Panics if the worker thread panicked.
    pub fn finish(mut self) -> Result<(), EmryError> {
        self.finish_with(FinishReason::Completed)
    }

    fn finish_with(&mut self, reason: FinishReason) -> Result<(), EmryError> {
        let Some(handle) = self.worker.take() else {
            return Ok(());
        };
        #[allow(clippy::cast_precision_loss)] // run durations fit f64 exactly
        let duration_secs = self.start.elapsed().as_secs_f64();
        let _ = self.producer.push(Event::RunFinished {
            duration_secs,
            reason,
        });
        // Also raise the stop flag: if the ring was full the RunFinished push
        // above was dropped, and the worker would otherwise never exit. The
        // worker drains the ring after stopping, so a pushed RunFinished is
        // still written; join() can never hang.
        self.stop.store(true, Ordering::Release);
        let worker_result = handle.join().expect("engine worker thread panicked");

        // summary.json (EMRY-016) once the worker has flushed everything.
        let summary_result = emry_store::write_json(
            &self.run_dir,
            SUMMARY_FILE,
            &Summary {
                run_id: self.run_id,
                project: self.project.clone(),
                duration_secs,
                reason,
                steps: self.step,
                dropped: self.producer.dropped(),
            },
        );
        worker_result.and(summary_result)
    }
}

impl Drop for RunHandle {
    fn drop(&mut self) {
        // Unfinished run: finish_with raises the stop flag and joins, so the
        // worker drains and exits even if the ring is full.
        if self.worker.is_some() {
            let _ = self.finish_with(FinishReason::Interrupted);
        }
    }
}

/// The worker thread: owns the consumer, sink, detectors, and processors.
struct Worker {
    consumer: EventConsumer,
    bus: Arc<EventBus>,
    sink: JsonlSink,
    registry: Arc<Mutex<MetricRegistry>>,
    detectors: Vec<(MetricId, AnomalyDetector)>,
    smoothers: Vec<(MetricId, Ema)>,
    throughput: Option<Throughput>,
    first_values: Vec<Option<f64>>,
    stop: Arc<AtomicBool>,
}

impl Worker {
    fn run(mut self) -> Result<(), EmryError> {
        loop {
            if self.stop.load(Ordering::Acquire) {
                break;
            }
            if let Some(event) = self.consumer.pop() {
                let finished = matches!(event, Event::RunFinished { .. });
                self.handle_event(&event);
                if finished {
                    break;
                }
            } else {
                std::thread::sleep(POLL_INTERVAL);
            }
        }
        // Drain anything still queued so the audit log is complete (bounded by
        // ring capacity), then flush and join the sink.
        while let Some(event) = self.consumer.pop() {
            self.handle_event(&event);
        }
        self.sink.finish()
    }

    /// Persist, publish, derive metric rows, and run anomaly detection for one
    /// event.
    fn handle_event(&mut self, event: &Event) {
        self.sink.write_event(event.clone());
        self.bus.publish(event);

        let Some(record) = self.index_metrics(event) else {
            return;
        };
        let (step, epoch, phase) = (record.step, record.epoch, record.phase);
        self.sink.write_metric(record);

        // Preserve configuration order, including multiple observers of the same id.
        let sample = |id: MetricId| {
            self.first_values[usize::from(id.index())].map(|value| Event::Metric {
                id,
                value,
                step,
                epoch,
                phase,
            })
        };
        for (id, detector) in &mut self.detectors {
            let Some(metric) = sample(*id) else { continue };
            for alert in detector.detect(&metric) {
                let alert_event = Event::Alert(alert);
                self.sink.write_event(alert_event.clone());
                self.bus.publish(&alert_event);
            }
        }

        // Derived values go only to the bus. Throughput sees the entire step once.
        let mut derived = Vec::new();
        for (id, ema) in &mut self.smoothers {
            if let Some(metric) = sample(*id) {
                derived.extend(ema.on_event(&metric));
            }
        }
        if let Some(throughput) = &mut self.throughput {
            derived.extend(throughput.on_event(event));
        }
        self.publish_derived(step, epoch, phase, derived);
    }

    fn publish_derived(&self, step: u64, epoch: u32, phase: Phase, derived: Vec<DerivedMetric>) {
        if derived.is_empty() {
            return;
        }
        let mut reg = self.registry.lock().expect("registry poisoned");
        let before = reg.len();
        let values: Vec<(MetricId, f64)> = derived
            .into_iter()
            .map(|d| (reg.register(&d.name), d.value))
            .collect();
        let new_names = reg.entries_from(before);
        drop(reg);
        // Announce any first-seen derived names (e.g. steps_per_sec) so live
        // observers label them, before the batch that uses them.
        if !new_names.is_empty() {
            self.bus
                .publish(&Event::MetricsRegistered { names: new_names });
        }
        self.bus.publish(&Event::MetricsBatch {
            step,
            epoch,
            phase,
            values,
        });
    }

    /// Resolve the log row and index the first value for each configured metric in one pass.
    fn index_metrics(&mut self, event: &Event) -> Option<MetricRecord> {
        let single;
        let (step, epoch, phase, pairs) = match event {
            Event::Metric {
                id,
                value,
                step,
                epoch,
                phase,
            } => {
                single = [(*id, *value)];
                (*step, *epoch, *phase, single.as_slice())
            }
            Event::MetricsBatch {
                step,
                epoch,
                phase,
                values,
            } => (*step, *epoch, *phase, values.as_slice()),
            _ => return None,
        };

        self.first_values.fill(None);
        let reg = self.registry.lock().expect("registry poisoned");
        let mut values = BTreeMap::new();
        for &(id, value) in pairs {
            // Observers use the first occurrence. Logs keep the last, including late ids.
            if let Some(slot) = self.first_values.get_mut(usize::from(id.index())) {
                slot.get_or_insert(value);
            }
            if let Some(name) = reg.name(id) {
                values.insert(name.to_owned(), value);
            }
        }
        Some(MetricRecord {
            step,
            epoch,
            phase,
            values,
        })
    }
}

/// Seconds since the Unix epoch as an `f64`.
fn unix_secs_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// `"loss"` -> `"Loss"` for alert labels.
fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    chars.next().map_or_else(String::new, |first| {
        first.to_uppercase().collect::<String>() + chars.as_str()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use emry_store::{EVENTS_FILE, METRICS_FILE};
    use std::path::Path;
    use std::sync::atomic::AtomicU32;

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new() -> Self {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let p =
                std::env::temp_dir().join(format!("emry-engine-test-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn config(dir: &Path) -> RunConfig {
        RunConfig {
            metric_names: vec!["loss".into(), "lr".into()],
            ..RunConfig::new("test-run", dir)
        }
    }

    fn lines(path: &Path) -> Vec<String> {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn checkpoint_is_recorded_in_the_event_log() {
        let dir = TempDir::new();
        let mut run = Engine::start(config(dir.path())).unwrap();
        run.checkpoint("/ckpt/step_10.pt", 10);
        run.finish().unwrap();
        let events = std::fs::read_to_string(dir.path().join(EVENTS_FILE)).unwrap();
        assert!(events.contains("CHECKPOINT") && events.contains("step_10.pt"));
    }

    #[test]
    fn stage_change_is_recorded_in_the_event_log() {
        let dir = TempDir::new();
        let mut run = Engine::start(config(dir.path())).unwrap();
        run.stage_change("reasoning", 5);
        run.finish().unwrap();
        let events = std::fs::read_to_string(dir.path().join(EVENTS_FILE)).unwrap();
        assert!(events.contains("STAGE_CHANGE") && events.contains("reasoning"));
    }

    #[test]
    fn synthetic_run_writes_events_and_metrics() {
        let dir = TempDir::new();
        let mut run = Engine::start(config(dir.path())).unwrap();
        let loss = run.register("loss");
        let lr = run.register("lr");
        for step in 0..50 {
            run.emit(&[(loss, 1.0 / f64::from(step + 1)), (lr, 1e-3)]);
        }
        run.finish().unwrap();

        let events = lines(&dir.path().join(EVENTS_FILE));
        let metrics = lines(&dir.path().join(METRICS_FILE));
        // RunStarted + MetricsRegistered + 50 batches + RunFinished.
        assert_eq!(events.len(), 53);
        assert_eq!(metrics.len(), 50);
        // First events are the lifecycle bookends + the name table; last is finish.
        assert!(events[0].contains("RUN_STARTED"));
        assert!(events[1].contains("METRICS_REGISTERED"));
        // The name table carries the registered names (so stream observers label).
        assert!(events[1].contains("loss") && events[1].contains("lr"));
        assert!(events.last().unwrap().contains("RUN_FINISHED"));
        // Metric rows carry resolved names.
        assert!(metrics[0].contains("\"loss\""));
        assert!(metrics[0].contains("\"lr\""));
    }

    #[test]
    fn nan_value_produces_alert_in_event_log() {
        let dir = TempDir::new();
        let mut run = Engine::start(config(dir.path())).unwrap();
        let loss = run.register("loss");
        run.emit(&[(loss, 1.0)]);
        run.emit(&[(loss, f64::NAN)]);
        run.finish().unwrap();

        let events = lines(&dir.path().join(EVENTS_FILE));
        let alerts: Vec<_> = events.iter().filter(|l| l.contains("ALERT")).collect();
        assert_eq!(alerts.len(), 1, "one NaN -> one alert");
        assert!(alerts[0].contains("CRITICAL"));
    }

    #[test]
    fn emit_dynamic_registers_and_writes_named_metrics() {
        let dir = TempDir::new();
        // No pre-registered metrics; rely on dynamic registration.
        let mut run = Engine::start(RunConfig::new("dyn", dir.path())).unwrap();
        let mut values = HashMap::new();
        values.insert("custom_metric".to_string(), 3.5);
        run.emit_dynamic(&values);
        run.finish().unwrap();

        let metrics = lines(&dir.path().join(METRICS_FILE));
        assert_eq!(metrics.len(), 1);
        assert!(metrics[0].contains("custom_metric"));
        assert!(metrics[0].contains("3.5"));
    }

    #[test]
    fn set_phase_records_transition() {
        let dir = TempDir::new();
        let mut run = Engine::start(config(dir.path())).unwrap();
        run.set_phase(Phase::Eval);
        run.finish().unwrap();

        let events = lines(&dir.path().join(EVENTS_FILE));
        assert!(events
            .iter()
            .any(|l| l.contains("PHASE_CHANGE") && l.contains("EVAL")));
    }

    #[test]
    fn drop_without_finish_flushes_as_interrupted() {
        let dir = TempDir::new();
        {
            let mut run = Engine::start(config(dir.path())).unwrap();
            let loss = run.register("loss");
            run.emit(&[(loss, 0.5)]);
            // No finish(): Drop must flush and mark the run interrupted.
        }
        let events = lines(&dir.path().join(EVENTS_FILE));
        assert!(events.last().unwrap().contains("RUN_FINISHED"));
        assert!(events.last().unwrap().contains("INTERRUPTED"));
    }

    #[test]
    fn start_fails_for_missing_directory() {
        let mut cfg = RunConfig::new("x", "/no/such/emry/dir");
        cfg.detect_anomalies = false;
        // matches! avoids requiring RunHandle: Debug (which unwrap_err needs).
        assert!(matches!(Engine::start(cfg), Err(EmryError::Io(_))));
    }

    #[test]
    fn writes_run_meta_config_and_summary_files() {
        use emry_store::{RunMetaFile, Summary, CONFIG_FILE, RUN_META_FILE, SUMMARY_FILE};

        let dir = TempDir::new();
        let mut cfg = config(dir.path());
        cfg.config = serde_json::json!({ "lr": 2e-5 });
        let mut run = Engine::start(cfg).unwrap();
        let run_id = run.run_id();
        let loss = run.register("loss");
        run.emit(&[(loss, 0.5)]);
        run.emit(&[(loss, 0.4)]);
        run.finish().unwrap();

        // run.meta carries the v4 run_id and mode.
        let meta: RunMetaFile =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join(RUN_META_FILE)).unwrap())
                .unwrap();
        assert_eq!(meta.run_id, run_id);
        assert_eq!(meta.project, "test-run");
        assert!(!meta.mode.is_empty());

        // config.json holds the hyperparameters verbatim.
        let cfg_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join(CONFIG_FILE)).unwrap())
                .unwrap();
        assert_eq!(cfg_json["lr"], 2e-5);

        // summary.json records the final counts and reason.
        let summary: Summary =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join(SUMMARY_FILE)).unwrap())
                .unwrap();
        assert_eq!(summary.run_id, run_id);
        assert_eq!(summary.steps, 2);
        assert_eq!(summary.reason, FinishReason::Completed);
    }

    #[test]
    fn derived_metrics_are_published_to_bus_not_persisted() {
        let dir = TempDir::new();
        let mut run = Engine::start(config(dir.path())).unwrap();
        let observer = run.bus().subscribe();
        let loss_ema = run.register("loss_ema");
        let sps = run.register("steps_per_sec");
        let loss = run.register("loss");
        for step in 0..10 {
            run.emit(&[(loss, 1.0 / f64::from(step + 1))]);
        }
        run.finish().unwrap();

        // The bus carries synthetic derived batches naming loss_ema / steps_per_sec.
        let seen: Vec<Event> = observer.try_iter().collect();
        let derived_ids: std::collections::HashSet<MetricId> = seen
            .iter()
            .filter_map(|e| match e {
                Event::MetricsBatch { values, .. } => Some(values.iter().map(|(id, _)| *id)),
                _ => None,
            })
            .flatten()
            .collect();
        assert!(derived_ids.contains(&loss_ema), "EMA published to bus");
        assert!(derived_ids.contains(&sps), "throughput published to bus");

        // …but derived metrics are not written to metrics.jsonl (raw only).
        let metrics = lines(&dir.path().join(METRICS_FILE));
        assert_eq!(metrics.len(), 10);
        assert!(metrics.iter().all(|l| !l.contains("loss_ema")));
    }

    #[test]
    fn batches_use_first_values_for_observers_and_last_values_for_logs() {
        let dir = TempDir::new();
        let mut cfg = config(dir.path());
        cfg.metric_names.push("loss".into());
        cfg.smoothing = Some(0.5);
        cfg.track_throughput = false;
        let mut run = Engine::start(cfg).expect("start run");
        let observer = run.bus().subscribe();
        let loss = run.register("loss");
        let lr = run.register("lr");
        let late = run.register("late");
        let loss_ema = run.register("loss_ema");
        let lr_ema = run.register("lr_ema");
        run.set_epoch(7);
        run.set_phase(Phase::Eval);
        run.emit(&[
            (lr, f64::NAN),
            (loss, 2.0),
            (loss, 9.0),
            (lr, 0.5),
            (late, 5.0),
        ]);
        run.emit(&[(lr, 1.0)]);
        run.emit(&[(lr, 2.0), (loss, 4.0)]);
        run.finish().expect("flush logs");

        let rows = lines(&dir.path().join(METRICS_FILE));
        let first: MetricRecord = serde_json::from_str(&rows[0]).expect("first row");
        assert_eq!(first.values.get("loss"), Some(&9.0));
        assert_eq!(first.values.get("lr"), Some(&0.5));
        assert_eq!(first.values.get("late"), Some(&5.0));

        let batch = |step, values| {
            Some(Event::MetricsBatch {
                step,
                epoch: 7,
                phase: Phase::Eval,
                values,
            })
        };
        let mut events = observer
            .try_iter()
            .skip_while(|e| !matches!(e, Event::MetricsBatch { .. }));
        assert!(matches!(
            events.next(),
            Some(Event::MetricsBatch { step: 0, .. })
        ));
        assert!(matches!(events.next(), Some(Event::Alert(alert)) if alert.step == Some(0)));
        assert_eq!(
            events.next(),
            batch(0, vec![(loss_ema, 2.0), (loss_ema, 2.0)])
        );
        assert_eq!(events.next(), batch(1, vec![(lr, 1.0)]));
        assert_eq!(events.next(), batch(1, vec![(lr_ema, 1.0)]));
        assert_eq!(events.next(), batch(2, vec![(lr, 2.0), (loss, 4.0)]));
        let expected = vec![(loss_ema, 3.0), (lr_ema, 1.5), (loss_ema, 3.0)];
        assert_eq!(events.next(), batch(2, expected));
    }

    #[test]
    fn single_metric_announces_ema_before_its_first_value_without_detectors() {
        let dir = TempDir::new();
        let mut cfg = config(dir.path());
        cfg.detect_anomalies = false;
        cfg.track_throughput = false;
        let mut run = Engine::start(cfg).expect("start run");
        let observer = run.bus().subscribe();
        let id = run.register("loss");
        let metric = Event::Metric {
            id,
            value: 1.0,
            step: 0,
            epoch: 0,
            phase: Phase::Train,
        };
        run.producer.push(metric.clone()).expect("enqueue metric");
        run.finish().expect("flush logs");

        let mut events = observer
            .try_iter()
            .skip_while(|e| !matches!(e, Event::Metric { .. }));
        assert_eq!(events.next(), Some(metric));
        let Some(Event::MetricsRegistered { names }) = events.next() else {
            panic!("expected EMA announcement");
        };
        assert_eq!(names.len(), 1);
        assert_eq!(names[0].1, "loss_ema");
        assert!(
            matches!(events.next(), Some(Event::MetricsBatch { values, .. })
            if values == [(names[0].0, 1.0)])
        );
    }

    #[test]
    fn derived_processors_can_be_disabled() {
        let dir = TempDir::new();
        let mut cfg = config(dir.path());
        cfg.smoothing = None;
        cfg.track_throughput = false;
        let mut run = Engine::start(cfg).unwrap();
        let observer = run.bus().subscribe();
        // Ids the derived series *would* use if enabled.
        let loss_ema = run.register("loss_ema");
        let sps = run.register("steps_per_sec");
        let loss = run.register("loss");
        for step in 0..5 {
            run.emit(&[(loss, f64::from(step))]);
        }
        run.finish().unwrap();

        // No bus event carries a derived id when both are disabled.
        let saw_derived = observer.try_iter().any(|e| {
            matches!(e, Event::MetricsBatch { values, .. }
                if values.iter().any(|(id, _)| *id == loss_ema || *id == sps))
        });
        assert!(!saw_derived, "no derived metrics when both are disabled");
    }

    #[test]
    fn run_id_is_uuid_v4() {
        let dir = TempDir::new();
        let run = Engine::start(config(dir.path())).unwrap();
        assert_eq!(run.run_id().get_version_num(), 4);
        run.finish().unwrap();
    }

    #[test]
    fn run_exposes_bus_for_observers() {
        let dir = TempDir::new();
        let mut run = Engine::start(config(dir.path())).unwrap();
        let observer = run.bus().subscribe();
        let loss = run.register("loss");
        run.emit(&[(loss, 0.1)]);
        run.finish().unwrap();
        // The observer saw events published during the run.
        assert!(observer.try_iter().count() >= 2); // RunStarted + batch (+finish)
    }
}
