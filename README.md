# fastcombine

Ultra-fast streaming WebM/Matroska chunk stitcher and video combiner written in Rust.

[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`fastcombine` eliminates `ffprobe` + `ffmpeg` process-spawn overhead and unnecessary software re-encoding when assembling chunked browser recordings (such as `MediaRecorder` segments in `VP8`, `VP9`, or `AV1` + `Opus`/`Vorbis`).

Instead of spawning N+1 external processes and decoding/re-encoding video frames, `fastcombine`:

1. **Streams & prefetches chunks in parallel** over a pooled HTTP/2 client (or reads local paths directly) with a bounded memory window.
2. **Parses EBML / Matroska containers directly in Rust** — handles unknown-size `Segment` / `Cluster` elements emitted by `MediaRecorder`.
3. **Verifies uniform copy-safe shape in-memory** (same video codec, resolution, `CodecPrivate`, and audio format).
4. **Canonicalizes & stitches with zero re-encoding**:
   - Normalizes track numbering (`video = 1`, `audio = 2`) across chunks whose stream indices swap between recorder restarts.
   - Omits/clears `AlphaMode=1` on opaque frames so WebKit/Safari plays stitched `.webm` files reliably.
   - Scales timestamps to `1 ms` ticks and rebases every `Cluster` and `SimpleBlock` / `BlockGroup` monotonically.
   - Writes `CuePoint` entries and patches `Segment` size, `Info.Duration`, and `SeekHead` in place.
5. **Seamlessly falls back to bounded `ffmpeg` (`-preset ultrafast -crf 28 -fps_mode vfr`)** only when inputs are non-WebM (e.g. `.mp4`) or change resolution/codec mid-stream.

---

## Verified Benchmark (85 × ~2.4 MiB = 203.25 MiB `1280×720` VP8+Opus WebM Chunks)

| Mode | Total Input | Output | Wall Time | Stitch Elapsed | Throughput | Peak RSS |
|---|---|---|---|---|---|---|
| `fastcombine stitch` (CLI) | 85 chunks (203.25 MiB) | 203.20 MiB `.webm` (681.78s) | **570 ms** | **86 ms** | — | 82.6 MiB |
| `fastcombine serve` (`POST /v1/combine`, localhost HTTP) | 85 chunks (203.25 MiB) | 203.20 MiB `.webm` (681.78s) | **666 ms** | **665 ms** | **305.0 MiB/s** | 97.6 MiB |

Verified with `ffprobe` (`0` non-monotonic packets across 11,560 video + 34,085 audio packets) and `ffmpeg -c copy -f segment` (`0` errors).

---

## Quick Start

### Build from source

```bash
cargo build --release
```

### CLI Usage

```bash
# Combine local files or HTTP/HTTPS URLs
fastcombine stitch --out combined.webm chunk_000.webm chunk_001.webm chunk_002.webm

# Or pass a newline-delimited manifest file
fastcombine stitch --out combined.webm --manifest urls.txt
```

### HTTP Service

```bash
FASTCOMBINE_BIND=127.0.0.1:8090 \
FASTCOMBINE_OUTPUT_DIR=/tmp/fastcombine \
fastcombine serve
```

Optional authentication: set `FASTCOMBINE_AUTH_TOKEN=...` and pass `X-Auth-Token` on `/v1/combine` and `/metrics`.

#### `POST /v1/combine`

```json
{
  "job_id": "session-123",
  "chunk_urls": [
    "https://example.com/chunk_000.webm",
    "https://example.com/chunk_001.webm"
  ],
  "output_path": "/tmp/fastcombine/session-123.webm"
}
```

Response (`200 OK`):

```json
{
  "output_path": "/tmp/fastcombine/session-123.webm",
  "content_type": "video/webm",
  "mode": "ebml_stitch",
  "codec_shape": "vp8,1280x720|opus,48000,1",
  "total_chunks": 2,
  "success_count": 2,
  "failed_chunks": [],
  "duration_ms": 16000,
  "bytes": 4915200,
  "elapsed_ms": 42
}
```

#### Endpoints

- `GET /healthz` — liveness probe (`{"engine":"fastcombine-rust","status":"ok"}`)
- `GET /metrics` — atomic runtime counters (`in_flight_jobs`, `total_jobs`, `total_ebml_stitch_jobs`, `total_fallback_jobs`, `avg_elapsed_ms`, etc.)
- `POST /v1/combine` — stitch or transcode chunk URLs/paths

### Docker

```bash
docker build -t fastcombine:latest .
docker run --rm -p 8090:8090 -v /tmp/fastcombine:/tmp/fastcombine fastcombine:latest
```

---

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `FASTCOMBINE_BIND` | `127.0.0.1:8090` | HTTP listen address (`serve`) |
| `FASTCOMBINE_OUTPUT_DIR` | `/tmp/fastcombine` | Base directory allowed for output files |
| `FASTCOMBINE_AUTH_TOKEN` | *(unset)* | Optional `X-Auth-Token` secret (constant-time verified) |
| `FASTCOMBINE_DOWNLOAD_CONCURRENCY` | `16` | Max concurrent chunk HTTP downloads per job |
| `FASTCOMBINE_PREFETCH_WINDOW` | `24` | Bounded out-of-order chunk buffer window |
| `FASTCOMBINE_MAX_TRANSCODES` | `4` | Global limit on concurrent FFmpeg fallback jobs |
| `FASTCOMBINE_FFMPEG_WORKERS_PER_JOB` | `4` | Concurrent per-chunk `ffmpeg` processes in fallback mode |
| `FASTCOMBINE_FFMPEG_THREADS` | `2` | `-threads` value passed to `libx264` in fallback mode |

---

## Testing

Requires `ffmpeg` and `ffprobe` in `PATH` for integration tests against real WebM (`vp8`, `vp9`, `opus`) and MP4 (`h264`, `aac`) media:

```bash
cargo test --release
```

## License

[MIT](LICENSE)
