//! axum HTTP + WebSocket server for the live web dashboard.
//!
//! Routes:
//! - `GET /` — the dashboard page (static; uPlot charts land in EMRY-041).
//! - `GET /healthz` — liveness probe.
//! - `GET /ws` — WebSocket streaming the [`WebState`] JSON at ≤10 Hz.
//!
//! A background task drains the event bus into a shared [`WebState`]; each WS
//! connection ticks at 10 Hz and sends the current snapshot. Throttling here (not
//! per-event) keeps the browser update rate bounded regardless of emit rate.

use crate::baseline::Baseline;
use crate::security::{serve_router, Role, WebSecurity};
use crate::state::WebState;
use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::http::header::CONTENT_TYPE;
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse};
use axum::routing::get;
use axum::Router;
use crossbeam_channel::Receiver;
use emry_core::{Event, MetricId};
use std::future::ready;
use std::net::SocketAddr;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

/// WebSocket push interval (10 Hz).
pub const PUSH_INTERVAL: Duration = Duration::from_millis(100);

/// Shared dashboard state behind a mutex (read by WS connections, written by the
/// event-draining task).
pub type SharedState = Arc<Mutex<WebState>>;

/// Live dashboard state and immutable comparison baseline for [`app_with_baseline`].
#[derive(Clone)]
pub struct AppState {
    /// Live dashboard state, drained from the event bus.
    pub live: SharedState,
    /// Comparison run series (empty when no `--compare` baseline is loaded).
    pub baseline: Arc<Baseline>,
}

const INDEX_HTML: &str = include_str!("index.html");

/// Builds the router over a shared state with no comparison baseline (for
/// testing routes and for [`serve`] to drive).
pub fn app(state: SharedState) -> Router {
    app_with_baseline(state, Arc::new(Baseline::default()))
}

/// Builds the router over a shared state and a comparison `baseline` exposed at
/// `/baseline`.
pub fn app_with_baseline(state: SharedState, baseline: Arc<Baseline>) -> Router {
    // The first request consumes the baseline. Router clones share the encoded bytes.
    let snapshot = Arc::new(LazyLock::new(move || {
        serde_json::to_vec(baseline.as_ref())
            .map(|bytes| ([(CONTENT_TYPE, "application/json")], Bytes::from(bytes)))
            .map_err(|err| (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))
    }));
    Router::new()
        .route("/", get(index))
        .route("/healthz", get(healthz))
        .route(
            "/baseline",
            get(move || ready(LazyLock::force(&snapshot).clone())),
        )
        .route("/ws", get(ws_handler))
        .with_state(state)
}

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn healthz() -> &'static str {
    "ok"
}

async fn ws_handler(ws: WebSocketUpgrade, State(state): State<SharedState>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| ws_loop(socket, state))
}

async fn ws_loop(mut socket: WebSocket, state: SharedState) {
    let mut ticker = tokio::time::interval(PUSH_INTERVAL);
    // Skip (not burst) missed ticks: if a snapshot serialization runs long, we
    // resume at the next interval instead of firing a rapid catch-up burst —
    // keeping the push rate at ≤10 Hz as intended.
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        ticker.tick().await;
        let snapshot = snapshot_json(&state);
        // axum 0.8: Message::Text carries Utf8Bytes (String: Into<Utf8Bytes>).
        if socket.send(Message::Text(snapshot.into())).await.is_err() {
            break; // client disconnected
        }
    }
}

/// Serializes the current shared state to JSON. Falls back to `{}` if a prior
/// panic poisoned the lock, so a WS connection degrades rather than crashes.
fn snapshot_json(state: &SharedState) -> String {
    match state.lock() {
        Ok(guard) => serde_json::to_string(&*guard).unwrap_or_else(|_| "{}".to_string()),
        Err(_) => "{}".to_string(),
    }
}

/// Spawns a task draining `events` into a fresh shared [`WebState`] and returns
/// it. The caller serves the [`app`] over the returned state.
///
/// The drain thread blocks on `recv()` and exits when the bus `Sender` is
/// dropped (i.e. the run ends). For `emry web`, the server runs for the process
/// lifetime, so this is the natural shutdown; there is no separate stop signal.
#[must_use]
pub fn spawn_state(events: Receiver<Event>) -> SharedState {
    spawn_state_with_labels(events, &[])
}

/// Like [`spawn_state`], but seeds metric `labels` (id → name) so the dashboard
/// shows real names instead of the `m{id}` fallback. The live bus carries only
/// [`MetricId`]s, so callers that know the names (e.g. the embedded SDK) pass
/// them here; the file-tail path resolves names from `metrics.jsonl`.
#[must_use]
pub fn spawn_state_with_labels(
    events: Receiver<Event>,
    labels: &[(MetricId, &str)],
) -> SharedState {
    let state: SharedState = Arc::new(Mutex::new(WebState::with_labels(labels)));
    let drain = Arc::clone(&state);
    std::thread::spawn(move || {
        while let Ok(event) = events.recv() {
            if let Ok(mut guard) = drain.lock() {
                guard.apply(&event);
            }
        }
    });
    state
}

/// Binds `addr`, drains `events` into the dashboard state, and serves the web UI.
///
/// # Errors
///
/// Returns an [`std::io::Error`] if the address cannot be bound or serving fails.
pub async fn serve(addr: SocketAddr, events: Receiver<Event>) -> std::io::Result<()> {
    serve_with_labels(addr, events, &[], WebSecurity::default()).await
}

/// Like [`serve`], but seeds metric `labels` for real metric names. Serves no
/// comparison baseline (`/baseline` returns an empty set); use
/// [`serve_with_baseline`] to add one.
///
/// # Errors
///
/// Returns an [`std::io::Error`] if the address cannot be bound or serving fails.
pub async fn serve_with_labels(
    addr: SocketAddr,
    events: Receiver<Event>,
    labels: &[(MetricId, &str)],
    security: WebSecurity,
) -> std::io::Result<()> {
    let state = spawn_state_with_labels(events, labels);
    serve_router(addr, app(state), security, Role::Viewer).await
}

/// Like [`serve_with_labels`], but also serves a comparison `baseline` (a prior
/// run's series) at `/baseline` for the dashboard's dashed overlay.
///
/// # Errors
///
/// Returns an [`std::io::Error`] if the address cannot be bound or serving fails.
pub async fn serve_with_baseline(
    addr: SocketAddr,
    events: Receiver<Event>,
    labels: &[(MetricId, &str)],
    baseline: Baseline,
    security: WebSecurity,
) -> std::io::Result<()> {
    let state = spawn_state_with_labels(events, labels);
    serve_router(
        addr,
        app_with_baseline(state, Arc::new(baseline)),
        security,
        Role::Viewer,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Method, Request};
    use emry_core::{MetricId, Phase};
    use http_body_util::BodyExt;
    use tower::ServiceExt; // for `oneshot`

    fn shared() -> SharedState {
        Arc::new(Mutex::new(WebState::default()))
    }

    #[tokio::test]
    async fn healthz_returns_ok() {
        let resp = app(shared())
            .oneshot(
                Request::builder()
                    .uri("/healthz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(&body[..], b"ok");
    }

    #[tokio::test]
    async fn index_serves_html() {
        let resp = app(shared())
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let html = std::str::from_utf8(&body).unwrap();
        assert!(html.starts_with("<!DOCTYPE html>"));
        // The dashboard ships its chart canvas, the WS wiring, and the brand
        // accent — and stays self-hosted (no external script/style URLs).
        assert!(html.contains("<canvas"));
        assert!(html.contains("/ws"));
        assert!(html.contains("#c4714a")); // terracotta
        // The WS scheme follows the page protocol (ws:// plaintext, wss:// under
        // TLS) rather than a hardcoded ws://, so the stream works with --tls-cert.
        assert!(html.contains("wss:") && html.contains("ws:"));
        // Self-hosted: no external plaintext or CDN URLs (air-gap friendly).
        assert!(!html.contains("http://"));
        assert!(!html.contains("https://"), "no CDN — air-gap friendly");
    }

    #[tokio::test]
    async fn unknown_route_404s() {
        let resp = app(shared())
            .oneshot(Request::builder().uri("/nope").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn baseline_route_shares_bytes_only_within_one_router() {
        use crate::baseline::BaselineSeries;
        use axum::http::header::CONTENT_LENGTH;

        async fn fetch(router: Router, method: Method, expected_len: usize) -> Bytes {
            let request = Request::builder()
                .method(method)
                .uri("/baseline")
                .body(Body::empty())
                .expect("baseline request");
            let resp = router.oneshot(request).await.expect("baseline route");
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(resp.headers()[CONTENT_TYPE], "application/json");
            if let Some(length) = resp.headers().get(CONTENT_LENGTH) {
                assert_eq!(length, expected_len.to_string().as_str());
            }
            resp.into_body().collect().await.expect("body").to_bytes()
        }

        let baseline = Arc::new(Baseline {
            metrics: vec![BaselineSeries {
                label: "loss".into(),
                steps: vec![0, 1],
                values: vec![1.0, 0.5],
            }],
        });
        let expected = serde_json::to_vec(baseline.as_ref()).expect("serializable baseline");
        let source = Arc::downgrade(&baseline);
        let state = shared();
        let router = app_with_baseline(state.clone(), baseline);
        let health = Request::get("/healthz")
            .body(Body::empty())
            .expect("request");
        let resp = router.clone().oneshot(health).await.expect("health check");
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(source.upgrade().is_some(), "health must stay lazy");

        let first = fetch(router.clone(), Method::GET, expected.len()).await;
        assert_eq!(first.as_ref(), expected.as_slice());
        assert!(source.upgrade().is_none(), "release the source");
        let head = fetch(router.clone(), Method::HEAD, expected.len()).await;
        assert!(head.is_empty(), "HEAD must omit the JSON body");
        let default_json = r#"{"metrics":[]}"#;
        let empty = fetch(app(state), Method::GET, default_json.len()).await;
        assert_eq!(empty, default_json);
        let repeat = fetch(router, Method::GET, expected.len()).await;
        assert_eq!(repeat, first);
        assert_eq!(repeat.as_ptr(), first.as_ptr());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn websocket_streams_live_state_after_baseline_request() -> std::io::Result<()> {
        use std::io::{BufReader, Read, Write};
        use std::net::TcpStream;
        use tokio::net::TcpListener;

        let state = shared();
        let router = app(state.clone());
        let request = Request::get("/baseline")
            .body(Body::empty())
            .expect("baseline request");
        let resp = router
            .clone()
            .oneshot(request)
            .await
            .expect("baseline route");
        assert_eq!(resp.status(), StatusCode::OK);

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(async move { axum::serve(listener, router).await });
        let timeout = Duration::from_secs(3);
        let mut stream = TcpStream::connect_timeout(&addr, timeout)?;
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        write!(
            stream,
            "GET /ws HTTP/1.1\r\nHost: {addr}\r\nConnection: Upgrade\r\n\
             Upgrade: websocket\r\nSec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
        )?;
        let mut bytes = BufReader::new(stream).bytes().take(4096);
        for step in [1, 2] {
            state.lock().expect("live state").step = step;
            let expected = snapshot_json(&state);
            let mut received = Vec::new();
            for byte in bytes.by_ref() {
                received.push(byte?);
                if received.ends_with(expected.as_bytes()) {
                    break;
                }
            }
            if step == 1 {
                assert!(received.starts_with(b"HTTP/1.1 101 "), "upgrade failed");
            }
            assert!(
                received.ends_with(expected.as_bytes()),
                "missing step {step}"
            );
        }
        server.abort();
        Ok(())
    }

    #[test]
    fn snapshot_reflects_drained_events() {
        let (tx, rx) = crossbeam_channel::bounded(256);
        let state = spawn_state(rx);
        tx.send(Event::MetricsBatch {
            step: 3,
            epoch: 0,
            phase: Phase::Train,
            values: vec![(MetricId(0), 0.5)],
        })
        .unwrap();
        // Wait for the drain task to apply it.
        let mut json = String::new();
        for _ in 0..100 {
            json = snapshot_json(&state);
            if json.contains("\"step\":3") {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            json.contains("\"step\":3"),
            "drain task applied the event: {json}"
        );
    }
}
