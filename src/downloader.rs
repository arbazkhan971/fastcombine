//! High-throughput pipelined chunk downloader supporting HTTP/HTTPS (HTTP/2 pooled)
//! and local filesystem paths with bounded memory prefetching.

use bytes::Bytes;
use reqwest::Client;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, Semaphore};

const DEFAULT_RETRY_ATTEMPTS: usize = 3;

#[derive(Debug, Clone)]
pub struct DownloadConfig {
    pub concurrency: usize,
    pub prefetch_window: usize,
    pub request_timeout: Duration,
}

impl Default for DownloadConfig {
    fn default() -> Self {
        Self {
            concurrency: 16,
            prefetch_window: 24,
            request_timeout: Duration::from_secs(60),
        }
    }
}

#[derive(Debug)]
pub struct ChunkFetchResult {
    pub index: usize,
    pub source: String,
    pub bytes: Result<Bytes, String>,
}

pub fn build_http_client(timeout: Duration) -> Result<Client, reqwest::Error> {
    Client::builder()
        .timeout(timeout)
        .connect_timeout(Duration::from_secs(10))
        .pool_max_idle_per_host(32)
        .pool_idle_timeout(Duration::from_secs(90))
        .tcp_nodelay(true)
        .build()
}

pub async fn fetch_one(client: &Client, source: &str) -> Result<Bytes, String> {
    if !source.starts_with("http://") && !source.starts_with("https://") {
        return tokio::fs::read(Path::new(source))
            .await
            .map(Bytes::from)
            .map_err(|e| format!("read file failed: {e}"));
    }

    let mut last_err = String::new();
    for attempt in 1..=DEFAULT_RETRY_ATTEMPTS {
        match client.get(source).send().await {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    match resp.bytes().await {
                        Ok(body) if !body.is_empty() => return Ok(body),
                        Ok(_) => return Err("empty chunk response body".to_string()),
                        Err(e) => last_err = format!("read body failed: {e}"),
                    }
                } else if status.as_u16() == 404 || status.as_u16() == 403 || status.as_u16() == 410
                {
                    return Err(format!("http status {}", status.as_u16()));
                } else {
                    last_err = format!("http status {}", status.as_u16());
                }
            }
            Err(e) => {
                last_err = format!("request failed: {e}");
            }
        }

        if attempt < DEFAULT_RETRY_ATTEMPTS {
            let backoff_ms = 200u64 * (1u64 << (attempt - 1));
            tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
        }
    }

    Err(last_err)
}

/// Streams chunks in strict ascending index order (`0..sources.len()`) while
/// fetching up to `concurrency` chunks ahead within `prefetch_window`.
pub fn stream_ordered_chunks(
    client: Client,
    sources: Vec<String>,
    cfg: DownloadConfig,
) -> mpsc::Receiver<ChunkFetchResult> {
    let total = sources.len();
    let window = cfg.prefetch_window.max(1);
    let concurrency = cfg.concurrency.clamp(1, 64);

    let (ordered_tx, ordered_rx) = mpsc::channel::<ChunkFetchResult>(4);

    tokio::spawn(async move {
        let sem = Arc::new(Semaphore::new(concurrency));
        let window_sem = Arc::new(Semaphore::new(window));
        let (raw_tx, mut raw_rx) = mpsc::channel::<(
            usize,
            String,
            Result<Bytes, String>,
            tokio::sync::OwnedSemaphorePermit,
        )>(window);

        let producer = tokio::spawn(async move {
            for (index, source) in sources.into_iter().enumerate() {
                let Ok(win_permit) = window_sem.clone().acquire_owned().await else {
                    break;
                };
                let Ok(net_permit) = sem.clone().acquire_owned().await else {
                    drop(win_permit);
                    break;
                };
                let cli = client.clone();
                let tx = raw_tx.clone();
                tokio::spawn(async move {
                    let res = fetch_one(&cli, &source).await;
                    drop(net_permit);
                    let _ = tx.send((index, source, res, win_permit)).await;
                });
            }
        });

        let mut next_idx = 0usize;
        let mut pending: BTreeMap<
            usize,
            (
                String,
                Result<Bytes, String>,
                tokio::sync::OwnedSemaphorePermit,
            ),
        > = BTreeMap::new();

        while let Some((idx, src, res, win_permit)) = raw_rx.recv().await {
            pending.insert(idx, (src, res, win_permit));
            while let Some((src, res, permit)) = pending.remove(&next_idx) {
                drop(permit);
                if ordered_tx
                    .send(ChunkFetchResult {
                        index: next_idx,
                        source: src,
                        bytes: res,
                    })
                    .await
                    .is_err()
                {
                    producer.abort();
                    return;
                }
                next_idx += 1;
            }
        }

        while next_idx < total {
            if let Some((src, res, permit)) = pending.remove(&next_idx) {
                drop(permit);
                let _ = ordered_tx
                    .send(ChunkFetchResult {
                        index: next_idx,
                        source: src,
                        bytes: res,
                    })
                    .await;
                next_idx += 1;
            } else {
                break;
            }
        }
        let _ = producer.await;
    });

    ordered_rx
}
