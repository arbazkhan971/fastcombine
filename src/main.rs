use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Json},
    routing::{get, post},
    Router,
};
use clap::{Parser, Subcommand};
use fastcombine::combine::{combine_chunks, CombineError, CombineOutput};
use fastcombine::downloader::{build_http_client, DownloadConfig};
use fastcombine::fallback::FallbackConfig;
use fastcombine::metrics::Metrics;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;

#[derive(Parser)]
#[command(
    name = "fastcombine",
    version,
    about = "Ultra-fast WebM/Matroska chunk stitcher and video combiner"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run the HTTP combine service
    Serve {
        #[arg(long, env = "FASTCOMBINE_BIND", default_value = "127.0.0.1:8090")]
        bind: String,
        #[arg(
            long,
            env = "FASTCOMBINE_OUTPUT_DIR",
            default_value = "/tmp/fastcombine"
        )]
        output_dir: PathBuf,
        #[arg(long, env = "FASTCOMBINE_AUTH_TOKEN")]
        auth_token: Option<String>,
        #[arg(long, env = "FASTCOMBINE_DOWNLOAD_CONCURRENCY", default_value_t = 16)]
        download_concurrency: usize,
        #[arg(long, env = "FASTCOMBINE_PREFETCH_WINDOW", default_value_t = 24)]
        prefetch_window: usize,
        #[arg(long, env = "FASTCOMBINE_MAX_TRANSCODES", default_value_t = 4)]
        max_transcodes: usize,
        #[arg(long, env = "FASTCOMBINE_FFMPEG_WORKERS_PER_JOB", default_value_t = 4)]
        ffmpeg_workers_per_job: usize,
        #[arg(long, env = "FASTCOMBINE_FFMPEG_THREADS", default_value_t = 2)]
        ffmpeg_threads: usize,
    },
    /// Combine local files or URLs from the command line
    Stitch {
        #[arg(long, short = 'o')]
        out: PathBuf,
        #[arg(long)]
        manifest: Option<PathBuf>,
        #[arg(long, default_value_t = 16)]
        download_concurrency: usize,
        #[arg(long, default_value_t = 24)]
        prefetch_window: usize,
        #[arg(long, default_value_t = 4)]
        ffmpeg_workers: usize,
        #[arg(long, default_value_t = 2)]
        ffmpeg_threads: usize,
        inputs: Vec<String>,
    },
}

#[derive(Clone)]
struct AppState {
    client: Client,
    output_dir: PathBuf,
    auth_token: Option<String>,
    download_cfg: DownloadConfig,
    fallback_cfg: FallbackConfig,
    metrics: Arc<Metrics>,
}

#[derive(Debug, Deserialize)]
struct CombineRequest {
    #[serde(default)]
    job_id: Option<String>,
    chunk_urls: Vec<String>,
    #[serde(default)]
    output_path: Option<String>,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    error: String,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "fastcombine=info".into()),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Serve {
            bind,
            output_dir,
            auth_token,
            download_concurrency,
            prefetch_window,
            max_transcodes,
            ffmpeg_workers_per_job,
            ffmpeg_threads,
        } => {
            tokio::fs::create_dir_all(&output_dir)
                .await
                .expect("create output_dir");
            let canonical_dir = std::fs::canonicalize(&output_dir).unwrap_or(output_dir);
            let client = build_http_client(Duration::from_secs(60)).expect("http client");
            let state = AppState {
                client,
                output_dir: canonical_dir.clone(),
                auth_token: auth_token.filter(|s| !s.is_empty()),
                download_cfg: DownloadConfig {
                    concurrency: download_concurrency.clamp(1, 64),
                    prefetch_window: prefetch_window.clamp(1, 128),
                    request_timeout: Duration::from_secs(60),
                },
                fallback_cfg: FallbackConfig {
                    workers_per_job: ffmpeg_workers_per_job.clamp(1, 8),
                    ffmpeg_threads: ffmpeg_threads.clamp(1, 8),
                    job_semaphore: Arc::new(Semaphore::new(max_transcodes.clamp(1, 16))),
                },
                metrics: Arc::new(Metrics::default()),
            };

            let app = Router::new()
                .route("/healthz", get(healthz))
                .route("/metrics", get(get_metrics))
                .route("/v1/combine", post(post_combine))
                .with_state(state);

            let addr: SocketAddr = bind.parse().expect("valid bind address");
            tracing::info!(%addr, output_dir = %canonical_dir.display(), "fastcombine listening");
            let listener = tokio::net::TcpListener::bind(addr).await.expect("bind");
            axum::serve(listener, app).await.expect("serve");
        }
        Commands::Stitch {
            out,
            manifest,
            download_concurrency,
            prefetch_window,
            ffmpeg_workers,
            ffmpeg_threads,
            mut inputs,
        } => {
            if let Some(m) = manifest {
                let text = std::fs::read_to_string(&m).expect("read manifest");
                let lines: Vec<String> = text
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty() && !l.starts_with('#'))
                    .map(ToString::to_string)
                    .collect();
                inputs.extend(lines);
            }
            let client = build_http_client(Duration::from_secs(60)).expect("http client");
            let dl_cfg = DownloadConfig {
                concurrency: download_concurrency,
                prefetch_window,
                request_timeout: Duration::from_secs(60),
            };
            let fb_cfg = FallbackConfig {
                workers_per_job: ffmpeg_workers,
                ffmpeg_threads,
                job_semaphore: Arc::new(Semaphore::new(4)),
            };
            match combine_chunks(&client, &inputs, &out, &dl_cfg, &fb_cfg).await {
                Ok(res) => {
                    println!("{}", serde_json::to_string_pretty(&res).unwrap());
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    std::process::exit(1);
                }
            }
        }
    }
}

async fn healthz() -> impl IntoResponse {
    Json(serde_json::json!({
        "engine": "fastcombine-rust",
        "status": "ok"
    }))
}

async fn get_metrics(State(state): State<AppState>, headers: HeaderMap) -> impl IntoResponse {
    if !authorized(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({"error": "unauthorized"})),
        );
    }
    (
        StatusCode::OK,
        Json(serde_json::to_value(state.metrics.snapshot()).unwrap()),
    )
}

async fn post_combine(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<CombineRequest>,
) -> impl IntoResponse {
    if !authorized(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(
                serde_json::to_value(ErrorBody {
                    error: "unauthorized".to_string(),
                })
                .unwrap(),
            ),
        );
    }

    if req.chunk_urls.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(
                serde_json::to_value(ErrorBody {
                    error: "chunk_urls must not be empty".to_string(),
                })
                .unwrap(),
            ),
        );
    }

    let output_hint = match resolve_safe_output_path(
        &state.output_dir,
        req.output_path.as_deref(),
        req.job_id.as_deref(),
    ) {
        Ok(p) => p,
        Err(msg) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::to_value(ErrorBody { error: msg }).unwrap()),
            );
        }
    };

    state.metrics.in_flight_jobs.fetch_add(1, Ordering::Relaxed);
    let result = combine_chunks(
        &state.client,
        &req.chunk_urls,
        &output_hint,
        &state.download_cfg,
        &state.fallback_cfg,
    )
    .await;
    state.metrics.in_flight_jobs.fetch_sub(1, Ordering::Relaxed);
    state.metrics.total_jobs.fetch_add(1, Ordering::Relaxed);

    match result {
        Ok(out) => {
            record_metrics(&state.metrics, &out);
            (StatusCode::OK, Json(serde_json::to_value(out).unwrap()))
        }
        Err(CombineError::InvalidRequest(msg)) => {
            state
                .metrics
                .total_failed_jobs
                .fetch_add(1, Ordering::Relaxed);
            (
                StatusCode::BAD_REQUEST,
                Json(serde_json::to_value(ErrorBody { error: msg }).unwrap()),
            )
        }
        Err(CombineError::Failed(msg)) => {
            state
                .metrics
                .total_failed_jobs
                .fetch_add(1, Ordering::Relaxed);
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(serde_json::to_value(ErrorBody { error: msg }).unwrap()),
            )
        }
    }
}

fn record_metrics(m: &Metrics, out: &CombineOutput) {
    if out.mode == "ebml_stitch" {
        m.total_ebml_stitch_jobs.fetch_add(1, Ordering::Relaxed);
    } else {
        m.total_fallback_jobs.fetch_add(1, Ordering::Relaxed);
    }
    m.total_chunks_processed
        .fetch_add(out.success_count as u64, Ordering::Relaxed);
    m.total_bytes_written
        .fetch_add(out.bytes, Ordering::Relaxed);
    m.total_elapsed_ms
        .fetch_add(out.elapsed_ms, Ordering::Relaxed);
}

fn authorized(state: &AppState, headers: &HeaderMap) -> bool {
    let Some(ref expected) = state.auth_token else {
        return true;
    };
    let Some(actual) = headers.get("x-auth-token").and_then(|v| v.to_str().ok()) else {
        return false;
    };
    expected.as_bytes().ct_eq(actual.as_bytes()).into()
}

fn resolve_safe_output_path(
    base_dir: &Path,
    requested: Option<&str>,
    job_id: Option<&str>,
) -> Result<PathBuf, String> {
    let candidate = match requested {
        Some(raw) if !raw.trim().is_empty() => {
            let p = Path::new(raw.trim());
            if p.components().any(|c| matches!(c, Component::ParentDir)) {
                return Err("output_path must not contain '..'".to_string());
            }
            if p.is_absolute() {
                if !p.starts_with(base_dir) {
                    return Err(format!(
                        "output_path must reside within {}",
                        base_dir.display()
                    ));
                }
                p.to_path_buf()
            } else {
                base_dir.join(p)
            }
        }
        _ => {
            let id = job_id
                .map(str::trim)
                .filter(|s| {
                    !s.is_empty()
                        && s.chars()
                            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
                })
                .map(ToString::to_string)
                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
            base_dir.join(format!("combined_{id}.webm"))
        }
    };

    if candidate.file_name().is_none() {
        return Err("output_path must include a filename".to_string());
    }
    Ok(candidate)
}
