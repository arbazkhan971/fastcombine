use axum::{
    extract::{Path as AxumPath, State},
    http::StatusCode,
    response::IntoResponse,
    routing::get,
    Router,
};
use fastcombine::combine::combine_chunks;
use fastcombine::downloader::{build_http_client, DownloadConfig};
use fastcombine::fallback::FallbackConfig;
use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;
use tempfile::TempDir;
use tokio::sync::Semaphore;

async fn start_fixture_server(files: HashMap<String, Vec<u8>>) -> String {
    let shared = Arc::new(files);
    let app = Router::new()
        .route(
            "/{name}",
            get(
                |AxumPath(name): AxumPath<String>,
                 State(map): State<Arc<HashMap<String, Vec<u8>>>>| async move {
                    match map.get(&name) {
                        Some(bytes) => (StatusCode::OK, bytes.clone()).into_response(),
                        None => (StatusCode::NOT_FOUND, "missing".to_string()).into_response(),
                    }
                },
            ),
        )
        .with_state(shared);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

fn gen_webm(path: &Path, vcodec: &str, size: &str, dur_s: &str, audio_first: bool, color: &str) {
    let filter_src = format!("color=c={color}:s={size}:r=15:d={dur_s}");
    let audio_src = format!("sine=frequency=440:sample_rate=48000:duration={dur_s}");
    let mut args = vec![
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        &filter_src,
        "-f",
        "lavfi",
        "-i",
        &audio_src,
    ];
    if audio_first {
        args.extend(["-map", "1:a:0", "-map", "0:v:0"]);
    } else {
        args.extend(["-map", "0:v:0", "-map", "1:a:0"]);
    }
    args.extend([
        "-c:v",
        vcodec,
        "-b:v",
        "150k",
        "-deadline",
        "realtime",
        "-cpu-used",
        "8",
        "-c:a",
        "libopus",
        "-ac",
        "1",
        "-y",
    ]);

    let status = Command::new("ffmpeg")
        .args(&args)
        .arg(path)
        .status()
        .expect("spawn ffmpeg generator");
    assert!(
        status.success(),
        "ffmpeg gen_webm failed for {}",
        path.display()
    );
}

fn gen_mp4(path: &Path, size: &str, dur_s: &str) {
    let filter_src = format!("color=c=blue:s={size}:r=15:d={dur_s}");
    let audio_src = format!("sine=frequency=520:sample_rate=48000:duration={dur_s}");
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            &filter_src,
            "-f",
            "lavfi",
            "-i",
            &audio_src,
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-y",
        ])
        .arg(path)
        .status()
        .expect("spawn ffmpeg mp4");
    assert!(status.success(), "ffmpeg gen_mp4 failed");
}

fn assert_ffmpeg_decodes_cleanly(media: &Path) {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(media)
        .args(["-f", "null", "-"])
        .output()
        .expect("run ffmpeg decode verify");
    let stderr = String::from_utf8_lossy(&out.stderr);
    // FFmpeg 8.0.1 (Ubuntu 26.04) emits a spurious `Error parsing Opus packet header.`
    // during `avformat_find_stream_info` even on unmodified FFmpeg-generated WebM/Opus files
    // while decoding every packet with 0 errors.
    let unexpected_stderr: Vec<&str> = stderr
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.contains("Error parsing Opus packet header."))
        .collect();
    assert!(
        out.status.success() && unexpected_stderr.is_empty(),
        "ffmpeg decode error for {}: status={:?} stderr={stderr}",
        media.display(),
        out.status
    );
}

#[tokio::test]
async fn e2e_vp8_opus_stitch_and_segment_cleanly() {
    let tmp = TempDir::new().unwrap();
    let sample_a = tmp.path().join("vp8_a.webm");
    let sample_b = tmp.path().join("vp8_b.webm");
    gen_webm(&sample_a, "libvpx", "640x360", "2", false, "navy");
    gen_webm(&sample_b, "libvpx", "640x360", "2", false, "darkgreen");

    let bytes_a = std::fs::read(&sample_a).unwrap();
    let bytes_b = std::fs::read(&sample_b).unwrap();

    let mut files = HashMap::new();
    let mut urls = Vec::new();
    for i in 0..20 {
        let name = format!("chunk_{i:02}.webm");
        files.insert(
            name.clone(),
            if i % 2 == 0 {
                bytes_a.clone()
            } else {
                bytes_b.clone()
            },
        );
        urls.push(name);
    }
    let base = start_fixture_server(files).await;
    let full_urls: Vec<String> = urls.into_iter().map(|n| format!("{base}/{n}")).collect();

    let out_hint = tmp.path().join("out_vp8.mp4");
    let client = build_http_client(Duration::from_secs(30)).unwrap();
    let res = combine_chunks(
        &client,
        &full_urls,
        &out_hint,
        &DownloadConfig::default(),
        &FallbackConfig {
            workers_per_job: 2,
            ffmpeg_threads: 2,
            job_semaphore: Arc::new(Semaphore::new(2)),
        },
    )
    .await
    .unwrap();

    assert_eq!(res.mode, "ebml_stitch");
    assert_eq!(res.content_type, "video/webm");
    assert_eq!(res.total_chunks, 20);
    assert_eq!(res.success_count, 20);
    assert!(res.failed_chunks.is_empty());
    assert!(res.duration_ms >= 35_000, "duration_ms={}", res.duration_ms);

    let out_file = Path::new(&res.output_path);
    assert_ffmpeg_decodes_cleanly(out_file);

    // Probe streams & confirm WebM segmenting works without re-encoding
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=index,codec_type,codec_name,width,height:format=duration",
            "-of",
            "compact",
        ])
        .arg(out_file)
        .output()
        .unwrap();
    let probe_str = String::from_utf8_lossy(&probe.stdout);
    assert!(probe_str.contains("codec_name=vp8"), "{probe_str}");
    assert!(probe_str.contains("codec_name=opus"), "{probe_str}");

    let seg_dir = tmp.path().join("segs");
    std::fs::create_dir_all(&seg_dir).unwrap();
    let seg_pattern = seg_dir.join("part_%03d.webm");
    let seg = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(out_file)
        .args([
            "-c",
            "copy",
            "-map",
            "0",
            "-segment_time",
            "10",
            "-f",
            "segment",
            "-reset_timestamps",
            "1",
        ])
        .arg(&seg_pattern)
        .output()
        .unwrap();
    assert!(
        seg.status.success(),
        "segment failed: {}",
        String::from_utf8_lossy(&seg.stderr)
    );
    let seg_count = std::fs::read_dir(&seg_dir).unwrap().count();
    assert!(
        seg_count >= 2,
        "expected multiple webm segments, got {seg_count}"
    );
}

#[tokio::test]
async fn e2e_vp9_alternating_track_order_normalizes_cleanly() {
    let tmp = TempDir::new().unwrap();
    let va = tmp.path().join("va.webm");
    let av = tmp.path().join("av.webm");
    gen_webm(&va, "libvpx-vp9", "640x360", "1", false, "maroon");
    gen_webm(&av, "libvpx-vp9", "640x360", "1", true, "teal");

    let mut files = HashMap::new();
    files.insert("va.webm".to_string(), std::fs::read(&va).unwrap());
    files.insert("av.webm".to_string(), std::fs::read(&av).unwrap());
    let base = start_fixture_server(files).await;

    let urls: Vec<String> = (0..10)
        .map(|i| {
            if i % 2 == 0 {
                format!("{base}/va.webm")
            } else {
                format!("{base}/av.webm")
            }
        })
        .collect();

    let client = build_http_client(Duration::from_secs(30)).unwrap();
    let res = combine_chunks(
        &client,
        &urls,
        &tmp.path().join("alt.webm"),
        &DownloadConfig::default(),
        &FallbackConfig {
            workers_per_job: 2,
            ffmpeg_threads: 2,
            job_semaphore: Arc::new(Semaphore::new(2)),
        },
    )
    .await
    .unwrap();

    assert_eq!(res.mode, "ebml_stitch");
    assert_eq!(res.success_count, 10);
    assert_ffmpeg_decodes_cleanly(Path::new(&res.output_path));
}

#[tokio::test]
async fn e2e_partial_failure_keeps_remaining_chunks() {
    let tmp = TempDir::new().unwrap();
    let c = tmp.path().join("ok.webm");
    gen_webm(&c, "libvpx", "640x360", "1", false, "black");
    let mut files = HashMap::new();
    files.insert("ok.webm".to_string(), std::fs::read(&c).unwrap());
    let base = start_fixture_server(files).await;

    let urls = vec![
        format!("{base}/ok.webm"),
        format!("{base}/ok.webm"),
        format!("{base}/missing.webm"),
        format!("{base}/ok.webm"),
        format!("{base}/ok.webm"),
    ];
    let client = build_http_client(Duration::from_secs(30)).unwrap();
    let res = combine_chunks(
        &client,
        &urls,
        &tmp.path().join("partial.webm"),
        &DownloadConfig::default(),
        &FallbackConfig {
            workers_per_job: 2,
            ffmpeg_threads: 2,
            job_semaphore: Arc::new(Semaphore::new(2)),
        },
    )
    .await
    .unwrap();

    assert_eq!(res.mode, "ebml_stitch");
    assert_eq!(res.total_chunks, 5);
    assert_eq!(res.success_count, 4);
    assert_eq!(res.failed_chunks.len(), 1);
    assert_eq!(res.failed_chunks[0].index, 2);
    assert_ffmpeg_decodes_cleanly(Path::new(&res.output_path));
}

#[tokio::test]
async fn e2e_resolution_mismatch_and_mp4_trigger_transcode_fallback() {
    let tmp = TempDir::new().unwrap();
    let a = tmp.path().join("640.webm");
    let b = tmp.path().join("320.webm");
    let mp4 = tmp.path().join("ios.mp4");
    gen_webm(&a, "libvpx", "640x360", "1", false, "red");
    gen_webm(&b, "libvpx", "320x240", "1", false, "green");
    gen_mp4(&mp4, "480x360", "1");

    let mut files = HashMap::new();
    files.insert("a.webm".to_string(), std::fs::read(&a).unwrap());
    files.insert("b.webm".to_string(), std::fs::read(&b).unwrap());
    files.insert("ios.mp4".to_string(), std::fs::read(&mp4).unwrap());
    let base = start_fixture_server(files).await;

    let client = build_http_client(Duration::from_secs(30)).unwrap();
    let fb = FallbackConfig {
        workers_per_job: 2,
        ffmpeg_threads: 2,
        job_semaphore: Arc::new(Semaphore::new(2)),
    };

    // 1. Resolution mismatch
    let res_mix = combine_chunks(
        &client,
        &[
            format!("{base}/a.webm"),
            format!("{base}/b.webm"),
            format!("{base}/a.webm"),
        ],
        &tmp.path().join("mix.webm"),
        &DownloadConfig::default(),
        &fb,
    )
    .await
    .unwrap();
    assert_eq!(res_mix.mode, "transcode_fallback");
    assert_eq!(res_mix.content_type, "video/mp4");
    assert_eq!(res_mix.success_count, 3);
    assert_ffmpeg_decodes_cleanly(Path::new(&res_mix.output_path));

    // 2. Non-WebM (.mp4) chunks
    let res_mp4 = combine_chunks(
        &client,
        &[format!("{base}/ios.mp4"), format!("{base}/ios.mp4")],
        &tmp.path().join("ios_out.webm"),
        &DownloadConfig::default(),
        &fb,
    )
    .await
    .unwrap();
    assert_eq!(res_mp4.mode, "transcode_fallback");
    assert_eq!(res_mp4.content_type, "video/mp4");
    assert_eq!(res_mp4.success_count, 2);
    assert_ffmpeg_decodes_cleanly(Path::new(&res_mp4.output_path));
}
