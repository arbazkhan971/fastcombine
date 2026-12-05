//! End-to-end combine orchestration: streams uniform copy-safe WebM chunks directly
//! through `WebmStitchWriter` in RAM, and falls back to bounded `ffmpeg` transcode+concat
//! only when inputs are non-WebM (e.g. MP4) or change shape mid-stream.

use crate::downloader::{stream_ordered_chunks, DownloadConfig};
use crate::ebml::{CanonicalShape, ParsedWebmChunk, WebmStitchWriter};
use crate::fallback::{transcode_and_concat, FallbackConfig};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CombineError {
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    #[error("combine failed: {0}")]
    Failed(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FailedChunk {
    pub index: usize,
    pub attempts: u32,
    pub error: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CombineOutput {
    pub output_path: String,
    pub content_type: String,
    pub mode: String,
    pub codec_shape: String,
    pub total_chunks: usize,
    pub success_count: usize,
    pub failed_chunks: Vec<FailedChunk>,
    pub duration_ms: u64,
    pub bytes: u64,
    pub elapsed_ms: u64,
}

pub fn replace_extension(path: &Path, ext: &str) -> PathBuf {
    let mut p = path.to_path_buf();
    p.set_extension(ext);
    p
}

pub async fn combine_chunks(
    client: &Client,
    sources: &[String],
    output_hint: &Path,
    download_cfg: &DownloadConfig,
    fallback_cfg: &FallbackConfig,
) -> Result<CombineOutput, CombineError> {
    if sources.is_empty() {
        return Err(CombineError::InvalidRequest(
            "chunk list is empty".to_string(),
        ));
    }
    let started = Instant::now();

    let webm_path = replace_extension(output_hint, "webm");
    let mp4_path = replace_extension(output_hint, "mp4");
    if let Some(parent) = webm_path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| CombineError::Failed(format!("create output dir failed: {e}")))?;
    }

    let mut rx = stream_ordered_chunks(client.clone(), sources.to_vec(), download_cfg.clone());

    let mut writer: Option<WebmStitchWriter<BufWriter<File>>> = None;
    let mut expected_shape: Option<CanonicalShape> = None;
    let mut failed_chunks: Vec<FailedChunk> = Vec::new();
    let mut success_count = 0usize;
    let mut fallback_reason: Option<String> = None;

    while let Some(chunk_res) = rx.recv().await {
        let bytes = match chunk_res.bytes {
            Ok(b) => b,
            Err(err) => {
                failed_chunks.push(FailedChunk {
                    index: chunk_res.index,
                    attempts: 1,
                    error: err,
                });
                continue;
            }
        };

        let parsed = match tokio::task::spawn_blocking(move || ParsedWebmChunk::parse(&bytes))
            .await
            .map_err(|e| CombineError::Failed(format!("parse task panicked: {e}")))?
        {
            Ok(p) => p,
            Err(ebml_err) => {
                if writer.is_none() {
                    // First valid chunk is non-WebM (e.g. iOS Safari `.mp4`) -> transcode fallback
                    fallback_reason = Some(format!("input is not copy-safe WebM: {ebml_err}"));
                    break;
                }
                // Corrupt single WebM chunk inside an otherwise WebM stream: preserve partial contract
                failed_chunks.push(FailedChunk {
                    index: chunk_res.index,
                    attempts: 1,
                    error: format!("invalid webm chunk: {ebml_err}"),
                });
                continue;
            }
        };

        if !parsed.shape.is_copy_safe() {
            fallback_reason = Some(format!(
                "codec shape {:?} is not WebM copy-safe",
                parsed.shape.display_string()
            ));
            break;
        }

        if let Some(ref shape) = expected_shape {
            if &parsed.shape != shape {
                fallback_reason = Some(format!(
                    "chunk {} shape {:?} differs from {:?}",
                    chunk_res.index,
                    parsed.shape.display_string(),
                    shape.display_string()
                ));
                break;
            }
        } else {
            let file = File::create(&webm_path)
                .map_err(|e| CombineError::Failed(format!("create output webm failed: {e}")))?;
            let bw = BufWriter::with_capacity(256 * 1024, file);
            let w = WebmStitchWriter::create(bw, &parsed)
                .map_err(|e| CombineError::Failed(format!("init webm writer failed: {e}")))?;
            expected_shape = Some(parsed.shape.clone());
            writer = Some(w);
        }

        if let Some(mut w) = writer.take() {
            let updated = tokio::task::spawn_blocking(move || {
                w.append_chunk(&parsed)?;
                Ok::<_, crate::ebml::EbmlError>(w)
            })
            .await
            .map_err(|e| CombineError::Failed(format!("stitch task panicked: {e}")))?
            .map_err(|e| CombineError::Failed(format!("stitch chunk failed: {e}")))?;
            writer = Some(updated);
            success_count += 1;
        }
    }

    drop(rx);

    if let Some(reason) = fallback_reason {
        drop(writer);
        let _ = tokio::fs::remove_file(&webm_path).await;
        tracing::info!(reason = %reason, chunks = sources.len(), "routing combine job to transcode_fallback");
        let fb = transcode_and_concat(client, sources, &mp4_path, download_cfg, fallback_cfg)
            .await
            .map_err(CombineError::Failed)?;
        return Ok(CombineOutput {
            output_path: fb.output_path.to_string_lossy().into_owned(),
            content_type: "video/mp4".to_string(),
            mode: "transcode_fallback".to_string(),
            codec_shape: reason,
            total_chunks: fb.total_chunks,
            success_count: fb.success_count,
            failed_chunks: fb.failed_chunks,
            duration_ms: 0,
            bytes: fb.bytes,
            elapsed_ms: started.elapsed().as_millis() as u64,
        });
    }

    let Some(w) = writer else {
        let first_err = failed_chunks
            .first()
            .map(|f| f.error.as_str())
            .unwrap_or("no valid chunks");
        let _ = tokio::fs::remove_file(&webm_path).await;
        return Err(CombineError::Failed(format!(
            "all {} chunks failed: {first_err}",
            sources.len()
        )));
    };

    if success_count == 0 {
        drop(w);
        let _ = tokio::fs::remove_file(&webm_path).await;
        return Err(CombineError::Failed("0 chunks succeeded".to_string()));
    }

    let (_bw, duration_ms, bytes) = tokio::task::spawn_blocking(move || w.finish())
        .await
        .map_err(|e| CombineError::Failed(format!("finish task panicked: {e}")))?
        .map_err(|e| CombineError::Failed(format!("finalize webm failed: {e}")))?;

    let shape_str = expected_shape
        .map(|s| s.display_string())
        .unwrap_or_else(|| "webm".to_string());

    Ok(CombineOutput {
        output_path: webm_path.to_string_lossy().into_owned(),
        content_type: "video/webm".to_string(),
        mode: "ebml_stitch".to_string(),
        codec_shape: shape_str,
        total_chunks: sources.len(),
        success_count,
        failed_chunks,
        duration_ms,
        bytes,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}
