//! Multi-run project dashboard: overlay every run in a log directory.
//!
//! Unlike the live single-run dashboard ([`crate::server`]), this serves a
//! **static snapshot** of a whole directory of runs — each run's per-metric
//! series, loaded once from `metrics.jsonl` — so a sweep can be compared on one
//! chart. Reload the page to pick up new/updated runs.
//!
//! `emry-web` stays free of `emry-store`: the caller (the CLI) loads the runs
//! and passes them in as these serializable types.

use axum::body::Bytes;
use axum::http::{header::CONTENT_TYPE, StatusCode};
use axum::response::Html;
use axum::routing::get;
use axum::Router;
use serde::Serialize;
use std::future::ready;
use std::net::SocketAddr;
use std::sync::{Arc, LazyLock};

/// One metric's series within a run.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ProjectSeries {
    /// Metric name.
    pub label: String,
    /// Step of each value (parallel to `values`).
    pub steps: Vec<u64>,
    /// Values (parallel to `steps`).
    pub values: Vec<f64>,
}

/// One run in the project (its directory name + its metric series).
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ProjectRun {
    /// Run-directory name (`{project}_{timestamp}`).
    pub name: String,
    /// The run's metric series, in first-seen order.
    pub metrics: Vec<ProjectSeries>,
}

/// A snapshot of all runs under a log directory, served to the overlay chart.
#[derive(Debug, Clone, Serialize, Default, PartialEq)]
pub struct Project {
    /// Runs, newest first.
    pub runs: Vec<ProjectRun>,
}

const PROJECT_HTML: &str = include_str!("project.html");

/// Builds the project-dashboard router over an immutable [`Project`] snapshot.
pub fn app_project(project: Arc<Project>) -> Router {
    // The first request consumes the snapshot. Router clones share the encoded bytes.
    let snapshot = Arc::new(LazyLock::new(move || {
        serde_json::to_vec(project.as_ref())
            .map(|bytes| ([(CONTENT_TYPE, "application/json")], Bytes::from(bytes)))
            .map_err(|err| (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))
    }));
    Router::new()
        .route("/", get(|| async { Html(PROJECT_HTML) }))
        .route("/healthz", get(|| async { "ok" }))
        .route(
            "/project",
            get(move || ready(LazyLock::force(&snapshot).clone())),
        )
}

/// Binds `addr` and serves the project dashboard (a static snapshot of `project`),
/// applying `security` (optional bearer token + TLS).
///
/// # Errors
///
/// Returns an [`std::io::Error`] if the address cannot be bound, the TLS material
/// cannot be loaded, or serving fails.
pub async fn serve_project(
    addr: SocketAddr,
    project: Project,
    security: crate::security::WebSecurity,
) -> std::io::Result<()> {
    // The multi-run project overlay exposes every run, so it requires admin.
    crate::security::serve_router(
        addr,
        app_project(Arc::new(project)),
        security,
        crate::security::Role::Admin,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Method, Request};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    fn sample() -> Project {
        Project {
            runs: vec![ProjectRun {
                name: "llama_20260101_120000".into(),
                metrics: vec![ProjectSeries {
                    label: "loss".into(),
                    steps: vec![0, 1],
                    values: vec![1.0, 0.5],
                }],
            }],
        }
    }

    #[tokio::test]
    async fn project_route_serves_the_snapshot() {
        let mut project = sample();
        project.runs[0].metrics[0].values[1] = f64::NAN;
        let expected = serde_json::to_vec(&project).expect("project is serializable");
        let project = Arc::new(project);
        let raw = Arc::downgrade(&project);
        let app = app_project(project);
        assert!(raw.upgrade().is_some(), "encoding must be lazy");

        for method in [Method::GET, Method::GET, Method::HEAD] {
            let request = Request::builder()
                .method(method.clone())
                .uri("/project")
                .body(Body::empty())
                .expect("valid project request");
            let resp = app
                .clone()
                .oneshot(request)
                .await
                .expect("infallible route");
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(resp.headers()[CONTENT_TYPE], "application/json");
            let body = resp.into_body().collect().await.expect("body").to_bytes();
            if method == Method::HEAD {
                assert!(body.is_empty(), "HEAD must omit the JSON body");
            } else {
                assert_eq!(body.as_ref(), expected.as_slice());
            }
            assert!(raw.upgrade().is_none(), "release the original series");
        }
    }

    #[tokio::test]
    async fn index_serves_self_hosted_html() {
        let resp = app_project(Arc::new(Project::default()))
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let html = std::str::from_utf8(&body).unwrap();
        assert!(html.contains("<canvas"));
        assert!(html.contains("/project"));
        assert!(!html.contains("https://"), "no CDN — air-gap friendly");
    }

    #[tokio::test]
    async fn healthz_ok() {
        let resp = app_project(Arc::new(Project::default()))
            .oneshot(
                Request::builder()
                    .uri("/healthz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }
}
