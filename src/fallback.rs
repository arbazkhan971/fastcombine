//! Bounded FFmpeg transcode fallback for non-WebM inputs (e.g. iOS Safari `.mp4`)
//! or mid-recording codec/resolution changes. Uses `-preset ultrafast -crf 28`,
//! bounded thread counts, and VFR timestamps to avoid inflating or drifting streams.

use crate::combine::FailedChunk;
use crate::downloader::{fetch_one, DownloadConfig};
use reqwest::Client;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::process::Command;
use tokio::sync::Semaphore;

const TRANSCODE_ATTEMPTS: usize = 3;

#[derive(Debug, Clone)]
pub struct FallbackConfig {
    pub workers_per_job: usize,
    pub ffmpeg_threads: usize,
    pub job_semaphore: Arc<Semaphore>,
}

pub struct FallbackResult {
    pub output_path: PathBuf,
    pub total_chunks: usize,
    pub success_count: usize,
    pub failed_chunks: Vec<FailedChunk>,
    pub bytes: u64,
}

pub async fn transcode_and_concat(
    client: &Client,
    sources: &[String],
    output_mp4: &Path,
    download_cfg: &DownloadConfig,
    cfg: &FallbackConfig,
) -> Result<FallbackResult, String> {
    let _job_permit = cfg
        .job_semaphore
        .clone()
        .acquire_owned()
        .await
        .map_err(|e| format!("transcode semaphore closed: {e}"))?;

    let parent = output_mp4
        .parent()
        .ok_or_else(|| "invalid fallback output path".to_string())?;
    tokio::fs::create_dir_all(parent)
        .await
        .map_err(|e| format!("create output parent failed: {e}"))?;

    let tmp_dir = parent.join(format!(".fc_tmp_{}", uuid::Uuid::new_v4()));
    tokio::fs::create_dir_all(&tmp_dir)
        .await
        .map_err(|e| format!("create temp dir failed: {e}"))?;

    let result = run_transcode_job(
        client,
        sources,
        output_mp4,
        &tmp_dir,
        download_cfg.concurrency.clamp(1, 16),
        cfg.workers_per_job.clamp(1, 8),
        cfg.ffmpeg_threads.clamp(1, 8),
    )
    .await;

    let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
    result
}

async fn run_transcode_job(
    client: &Client,
    sources: &[String],
    output_mp4: &Path,
    tmp_dir: &Path,
    dl_concurrency: usize,
    ffmpeg_workers: usize,
    ffmpeg_threads: usize,
) -> Result<FallbackResult, String> {
    let dl_sem = Arc::new(Semaphore::new(dl_concurrency));
    let ff_sem = Arc::new(Semaphore::new(ffmpeg_workers));

    let mut handles = Vec::with_capacity(sources.len());
    for (index, src) in sources.iter().enumerate() {
        let cli = client.clone();
        let src = src.clone();
        let tmp_dir = tmp_dir.to_path_buf();
        let dl_sem = dl_sem.clone();
        let ff_sem = ff_sem.clone();

        handles.push(tokio::spawn(async move {
            let raw_path = tmp_dir.join(format!("in_{index:05}.bin"));
            let out_path = tmp_dir.join(format!("out_{index:05}.mp4"));

            let bytes = {
                let _p = dl_sem
                    .acquire_owned()
                    .await
                    .map_err(|e| (0u32, e.to_string()))?;
                fetch_one(&cli, &src).await.map_err(|e| (0u32, e))?
            };

            tokio::fs::write(&raw_path, &bytes)
                .await
                .map_err(|e| (0u32, format!("write temp chunk: {e}")))?;

            let _fp = ff_sem
                .acquire_owned()
                .await
                .map_err(|e| (1u32, e.to_string()))?;
            let mut last_err = String::new();
            let mut attempts = 0u32;
            for attempt in 1..=TRANSCODE_ATTEMPTS {
                attempts = attempt as u32;
                let _ = tokio::fs::remove_file(&out_path).await;
                match transcode_chunk(&raw_path, &out_path, ffmpeg_threads).await {
                    Ok(()) => {
                        let _ = tokio::fs::remove_file(&raw_path).await;
                        return Ok(out_path);
                    }
                    Err(e) => {
                        last_err = e;
                        if attempt < TRANSCODE_ATTEMPTS {
                            tokio::time::sleep(std::time::Duration::from_secs(attempt as u64))
                                .await;
                        }
                    }
                }
            }
            let _ = tokio::fs::remove_file(&raw_path).await;
            Err((attempts, last_err))
        }));
    }

    let mut transcoded_paths: Vec<Option<PathBuf>> = vec![None; sources.len()];
    let mut failed_chunks = Vec::new();
    for (idx, h) in handles.into_iter().enumerate() {
        match h.await {
            Ok(Ok(p)) => transcoded_paths[idx] = Some(p),
            Ok(Err((attempts, error))) => failed_chunks.push(FailedChunk {
                index: idx,
                attempts: attempts.max(1),
                error,
            }),
            Err(e) => failed_chunks.push(FailedChunk {
                index: idx,
                attempts: 1,
                error: format!("worker join error: {e}"),
            }),
        }
    }

    let kept: Vec<PathBuf> = transcoded_paths.into_iter().flatten().collect();
    if kept.is_empty() {
        let first = failed_chunks
            .first()
            .map(|f| f.error.as_str())
            .unwrap_or("no chunks succeeded");
        return Err(format!(
            "all {} fallback chunks failed: {first}",
            sources.len()
        ));
    }

    let list_path = tmp_dir.join("concat_list.txt");
    let mut list_body = String::new();
    for p in &kept {
        let s = p.to_string_lossy().replace('\'', "'\\''");
        list_body.push_str(&format!("file '{s}'\n"));
    }
    tokio::fs::write(&list_path, &list_body)
        .await
        .map_err(|e| format!("write concat list: {e}"))?;

    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
        ])
        .arg(&list_path)
        .args(["-c", "copy", "-movflags", "+faststart", "-y"])
        .arg(output_mp4)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|e| format!("spawn ffmpeg concat failed: {e}"))?;

    if !status.status.success() {
        let stderr = String::from_utf8_lossy(&status.stderr);
        return Err(format!("ffmpeg concat failed: {stderr}"));
    }

    let meta = tokio::fs::metadata(output_mp4)
        .await
        .map_err(|e| format!("stat fallback output failed: {e}"))?;

    Ok(FallbackResult {
        output_path: output_mp4.to_path_buf(),
        total_chunks: sources.len(),
        success_count: kept.len(),
        failed_chunks,
        bytes: meta.len(),
    })
}

async fn transcode_chunk(input: &Path, output: &Path, threads: usize) -> Result<(), String> {
    let threads_str = threads.to_string();
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(input)
        .args([
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "28",
            "-threads",
            &threads_str,
            "-c:a",
            "aac",
            "-fps_mode",
            "vfr",
            "-y",
        ])
        .arg(output)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|e| format!("spawn ffmpeg transcode failed: {e}"))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("ffmpeg transcode failed: {stderr}"));
    }
    Ok(())
}
