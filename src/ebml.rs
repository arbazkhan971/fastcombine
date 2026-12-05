//! Pure-Rust EBML / Matroska / WebM parser and canonical zero-reencode stitcher.
//!
//! Browsers recording via `MediaRecorder` frequently emit uniform WebM chunks
//! (e.g. VP8/VP9/AV1 + Opus/Vorbis) that cannot be safely concatenated with
//! byte-level appending because:
//! - Container headers repeat per chunk and `Segment`/`Cluster` sizes are unknown;
//! - Track numbers (`video`/`audio`) can swap order between recorder restarts;
//! - Each chunk resets `Cluster` timestamps to ~0 ms;
//! - Some browsers signal `AlphaMode = 1` on opaque frames, breaking WebKit playback.
//!
//! This module normalizes those in a single streaming pass directly in Rust without
//! spawning `ffprobe` or `ffmpeg`, producing a canonical seekable WebM with `SeekHead`,
//! `Info` duration, normalized tracks (`video = 1`, `audio = 2`), monotonically
//! rebased timestamps, and `Cues`.

use std::io::{self, Seek, SeekFrom, Write};
use thiserror::Error;

// EBML & Matroska Element IDs
const ID_EBML: u32 = 0x1A45_DFA3;
const ID_DOC_TYPE: u32 = 0x4282;
const ID_DOC_TYPE_VERSION: u32 = 0x4287;
const ID_DOC_TYPE_READ_VERSION: u32 = 0x4285;
const ID_EBML_VERSION: u32 = 0x4286;
const ID_EBML_READ_VERSION: u32 = 0x42F7;
const ID_EBML_MAX_ID_LENGTH: u32 = 0x42F2;
const ID_EBML_MAX_SIZE_LENGTH: u32 = 0x42F3;

const ID_SEGMENT: u32 = 0x1853_8067;
const ID_SEEK_HEAD: u32 = 0x114D_9B74;
const ID_SEEK: u32 = 0x4DBB;
const ID_SEEK_ID: u32 = 0x53AB;
const ID_SEEK_POSITION: u32 = 0x53AC;
const ID_VOID: u32 = 0xEC;

const ID_INFO: u32 = 0x1549_A966;
const ID_TIMESTAMP_SCALE: u32 = 0x002A_D7B1;
const ID_MUXING_APP: u32 = 0x4D80;
const ID_WRITING_APP: u32 = 0x5741;
const ID_DURATION: u32 = 0x4489;

const ID_TRACKS: u32 = 0x1654_AE6B;
const ID_TRACK_ENTRY: u32 = 0xAE;
const ID_TRACK_NUMBER: u32 = 0xD7;
const ID_TRACK_UID: u32 = 0x73C5;
const ID_TRACK_TYPE: u32 = 0x83;
const ID_CODEC_ID: u32 = 0x86;
const ID_CODEC_PRIVATE: u32 = 0x63A2;
const ID_CODEC_DELAY: u32 = 0x56AA;
const ID_SEEK_PRE_ROLL: u32 = 0x56BB;
const ID_VIDEO: u32 = 0xE0;
const ID_PIXEL_WIDTH: u32 = 0xB0;
const ID_PIXEL_HEIGHT: u32 = 0xBA;
const ID_ALPHA_MODE: u32 = 0x53C0;
const ID_AUDIO: u32 = 0xE1;
const ID_SAMPLING_FREQUENCY: u32 = 0xB5;
const ID_CHANNELS: u32 = 0x9F;

const ID_CLUSTER: u32 = 0x1F43_B675;
const ID_TIMESTAMP: u32 = 0xE7;
const ID_BLOCK_GROUP: u32 = 0xA0;
const ID_BLOCK: u32 = 0xA1;
const ID_SIMPLE_BLOCK: u32 = 0xA3;
const ID_REFERENCE_BLOCK: u32 = 0xFB;
const ID_DISCARD_PADDING: u32 = 0x75A2;

const ID_CUES: u32 = 0x1C53_BB6B;
const ID_CUE_POINT: u32 = 0xBB;
const ID_CUE_TIME: u32 = 0xB3;
const ID_CUE_TRACK_POSITIONS: u32 = 0xB7;
const ID_CUE_TRACK: u32 = 0xF7;
const ID_CUE_CLUSTER_POSITION: u32 = 0xF1;

const ID_TAGS: u32 = 0x1254_C367;
const ID_ATTACHMENTS: u32 = 0x1941_A469;
const ID_CHAPTERS: u32 = 0x1043_A770;

const TRACK_TYPE_VIDEO: u64 = 1;
const TRACK_TYPE_AUDIO: u64 = 2;

const CANONICAL_VIDEO_TRACK: u8 = 1;
const CANONICAL_AUDIO_TRACK: u8 = 2;
const SEEKHEAD_RESERVE_BYTES: usize = 128;

#[derive(Debug, Error)]
pub enum EbmlError {
    #[error("unexpected end of input")]
    UnexpectedEof,
    #[error("invalid EBML VINT encoding")]
    InvalidVint,
    #[error("not a WebM/Matroska EBML header (doc_type={0:?})")]
    UnsupportedDocType(String),
    #[error("missing Segment element")]
    MissingSegment,
    #[error("missing Tracks element")]
    MissingTracks,
    #[error("unsupported track layout: {0}")]
    UnsupportedTracks(String),
    #[error("io error: {0}")]
    Io(#[from] io::Error),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackSpec {
    pub track_number: u64,
    pub track_type: u64,
    pub codec_id: String,
    pub codec_private: Option<Vec<u8>>,
    pub codec_delay: Option<u64>,
    pub seek_pre_roll: Option<u64>,
    pub pixel_width: Option<u64>,
    pub pixel_height: Option<u64>,
    pub sampling_frequency_bits: Option<u64>,
    pub channels: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalShape {
    pub video_codec_id: String,
    pub pixel_width: u64,
    pub pixel_height: u64,
    pub video_codec_private: Option<Vec<u8>>,
    pub audio: Option<AudioShape>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioShape {
    pub codec_id: String,
    pub sampling_frequency_bits: u64,
    pub channels: u64,
    pub codec_private: Option<Vec<u8>>,
    pub codec_delay: Option<u64>,
    pub seek_pre_roll: Option<u64>,
}

impl CanonicalShape {
    pub fn display_string(&self) -> String {
        let v_short = self
            .video_codec_id
            .strip_prefix("V_")
            .unwrap_or(&self.video_codec_id)
            .to_ascii_lowercase();
        let v_part = format!("{v_short},{}x{}", self.pixel_width, self.pixel_height);
        match &self.audio {
            Some(a) => {
                let a_short = a
                    .codec_id
                    .strip_prefix("A_")
                    .unwrap_or(&a.codec_id)
                    .to_ascii_lowercase();
                let hz = f64::from_bits(a.sampling_frequency_bits) as u64;
                format!("{v_part}|{a_short},{hz},{}", a.channels)
            }
            None => v_part,
        }
    }

    pub fn is_copy_safe(&self) -> bool {
        let video_ok = matches!(self.video_codec_id.as_str(), "V_VP8" | "V_VP9" | "V_AV1")
            && self.pixel_width > 0
            && self.pixel_height > 0;
        if !video_ok {
            return false;
        }
        match &self.audio {
            Some(a) => matches!(a.codec_id.as_str(), "A_OPUS" | "A_VORBIS"),
            None => true,
        }
    }
}

#[derive(Debug, Clone)]
pub enum ClusterItem {
    SimpleBlock(Vec<u8>),
    BlockGroup(Vec<u8>),
}

#[derive(Debug, Clone)]
pub struct ParsedCluster {
    pub raw_timestamp: u64,
    pub items: Vec<ClusterItem>,
}

#[derive(Debug, Clone)]
pub struct ParsedWebmChunk {
    pub doc_type: String,
    pub timestamp_scale_ns: u64,
    pub video_track: TrackSpec,
    pub audio_track: Option<TrackSpec>,
    pub shape: CanonicalShape,
    pub clusters: Vec<ParsedCluster>,
}

impl ParsedWebmChunk {
    /// Parse an entire WebM/Matroska chunk from memory.
    pub fn parse(data: &[u8]) -> Result<Self, EbmlError> {
        let mut pos = 0usize;
        let mut doc_type: Option<String> = None;

        // Read top-level elements until Segment is found
        let mut segment_range: Option<(usize, usize)> = None;
        while pos < data.len() {
            let (id, hdr_len, payload_range) = read_element(data, pos)?;
            match id {
                ID_EBML => {
                    doc_type = parse_ebml_doc_type(&data[payload_range.0..payload_range.1])?;
                    pos = payload_range.1;
                }
                ID_SEGMENT => {
                    segment_range = Some(payload_range);
                    break;
                }
                _ => {
                    pos = payload_range.1.max(pos + hdr_len);
                }
            }
        }

        let dt = doc_type.unwrap_or_else(|| "matroska".to_string());
        if dt != "webm" && dt != "matroska" {
            return Err(EbmlError::UnsupportedDocType(dt));
        }

        let (seg_start, seg_end) = segment_range.ok_or(EbmlError::MissingSegment)?;
        let seg_slice = &data[seg_start..seg_end];

        let mut timestamp_scale_ns = 1_000_000u64;
        let mut tracks: Vec<TrackSpec> = Vec::new();
        let mut clusters: Vec<ParsedCluster> = Vec::new();

        let mut sp = 0usize;
        while sp < seg_slice.len() {
            let (id, _hdr_len, size_opt, val_start) = read_element_header(seg_slice, sp)?;
            match id {
                ID_INFO => {
                    let end = size_opt
                        .map(|s| val_start.saturating_add(s).min(seg_slice.len()))
                        .unwrap_or(seg_slice.len());
                    if let Some(scale) = parse_info_timestamp_scale(&seg_slice[val_start..end])? {
                        timestamp_scale_ns = scale;
                    }
                    sp = end;
                }
                ID_TRACKS => {
                    let end = size_opt
                        .map(|s| val_start.saturating_add(s).min(seg_slice.len()))
                        .unwrap_or(seg_slice.len());
                    tracks = parse_tracks(&seg_slice[val_start..end])?;
                    sp = end;
                }
                ID_CLUSTER => {
                    let (cluster, next_sp) = parse_cluster(seg_slice, val_start, size_opt)?;
                    clusters.push(cluster);
                    sp = next_sp;
                }
                _ => {
                    if let Some(s) = size_opt {
                        sp = val_start.saturating_add(s).min(seg_slice.len());
                    } else {
                        // Unknown-size non-Cluster element inside Segment: cannot jump cleanly
                        break;
                    }
                }
            }
        }

        let mut video_track: Option<TrackSpec> = None;
        let mut audio_track: Option<TrackSpec> = None;
        for t in tracks {
            match t.track_type {
                TRACK_TYPE_VIDEO if video_track.is_none() => video_track = Some(t),
                TRACK_TYPE_AUDIO if audio_track.is_none() => audio_track = Some(t),
                _ => {}
            }
        }

        let video = video_track
            .ok_or_else(|| EbmlError::UnsupportedTracks("missing video track".to_string()))?;

        let shape = CanonicalShape {
            video_codec_id: video.codec_id.clone(),
            pixel_width: video.pixel_width.unwrap_or(0),
            pixel_height: video.pixel_height.unwrap_or(0),
            video_codec_private: video.codec_private.clone(),
            audio: audio_track.as_ref().map(|a| AudioShape {
                codec_id: a.codec_id.clone(),
                sampling_frequency_bits: a
                    .sampling_frequency_bits
                    .unwrap_or_else(|| 48_000.0f64.to_bits()),
                channels: a.channels.unwrap_or(1),
                codec_private: a.codec_private.clone(),
                codec_delay: a.codec_delay,
                seek_pre_roll: a.seek_pre_roll,
            }),
        };

        Ok(Self {
            doc_type: dt,
            timestamp_scale_ns: timestamp_scale_ns.max(1),
            video_track: video,
            audio_track,
            shape,
            clusters,
        })
    }
}

#[derive(Debug, Clone)]
struct CueEntry {
    time_ms: u64,
    cluster_segment_offset: u64,
}

/// Canonical WebM streaming writer that normalizes track ordering (`video=1`, `audio=2`),
/// clears `AlphaMode`, rebases timestamps monotonically, writes `Cues`, and patches
/// `Segment` size, `Duration`, and `SeekHead` in place.
pub struct WebmStitchWriter<W: Write + Seek> {
    writer: W,
    segment_data_start: u64,
    segment_size_pos: u64,
    info_segment_offset: u64,
    duration_value_pos: u64,
    tracks_segment_offset: u64,
    shape: CanonicalShape,
    running_offset_ms: i64,
    last_video_step_ms: i64,
    last_audio_step_ms: i64,
    total_duration_ms: u64,
    cues: Vec<CueEntry>,
}

#[derive(Default)]
struct ChunkTimingTracker {
    video_max_rel_ms: Option<i64>,
    audio_max_rel_ms: Option<i64>,
    prev_video_ts_ms: Option<i64>,
    prev_audio_ts_ms: Option<i64>,
    video_deltas: Vec<i64>,
    audio_deltas: Vec<i64>,
}

impl ChunkTimingTracker {
    fn observe(&mut self, dst_trk: u8, rel_to_base: i64) {
        if dst_trk == CANONICAL_VIDEO_TRACK {
            self.video_max_rel_ms = Some(
                self.video_max_rel_ms
                    .map_or(rel_to_base, |m| m.max(rel_to_base)),
            );
            if let Some(prev) = self.prev_video_ts_ms {
                let d = rel_to_base - prev;
                if (5..=250).contains(&d) {
                    self.video_deltas.push(d);
                }
            }
            self.prev_video_ts_ms = Some(rel_to_base);
        } else if dst_trk == CANONICAL_AUDIO_TRACK {
            self.audio_max_rel_ms = Some(
                self.audio_max_rel_ms
                    .map_or(rel_to_base, |m| m.max(rel_to_base)),
            );
            if let Some(prev) = self.prev_audio_ts_ms {
                let d = rel_to_base - prev;
                if (5..=250).contains(&d) {
                    self.audio_deltas.push(d);
                }
            }
            self.prev_audio_ts_ms = Some(rel_to_base);
        }
    }
}

impl<W: Write + Seek> WebmStitchWriter<W> {
    pub fn create(mut writer: W, sample: &ParsedWebmChunk) -> Result<Self, EbmlError> {
        // 1. EBML header
        let ebml_header = build_ebml_header();
        writer.write_all(&ebml_header)?;

        // 2. Segment element ID + 8-byte placeholder size
        write_id(&mut writer, ID_SEGMENT)?;
        let segment_size_pos = writer.stream_position()?;
        writer.write_all(&[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF])?;
        let segment_data_start = writer.stream_position()?;

        // 3. Reserved Void slot for SeekHead
        let void_hdr = [
            0xEC,
            0x40 | ((SEEKHEAD_RESERVE_BYTES as u16 - 3) >> 8) as u8,
            ((SEEKHEAD_RESERVE_BYTES - 3) & 0xFF) as u8,
        ];
        writer.write_all(&void_hdr)?;
        let zeros = vec![0u8; SEEKHEAD_RESERVE_BYTES - void_hdr.len()];
        writer.write_all(&zeros)?;

        // 4. Info element (with 8-byte f64 Duration placeholder)
        let info_pos = writer.stream_position()?;
        let info_segment_offset = info_pos - segment_data_start;
        let (info_bytes, duration_rel_pos) = build_info_element(0.0);
        writer.write_all(&info_bytes)?;
        let duration_value_pos = info_pos + duration_rel_pos as u64;

        // 5. Canonical Tracks element (Video = 1, Audio = 2, no AlphaMode)
        let tracks_pos = writer.stream_position()?;
        let tracks_segment_offset = tracks_pos - segment_data_start;
        let tracks_bytes = build_tracks_element(&sample.video_track, sample.audio_track.as_ref());
        writer.write_all(&tracks_bytes)?;

        Ok(Self {
            writer,
            segment_data_start,
            segment_size_pos,
            info_segment_offset,
            duration_value_pos,
            tracks_segment_offset,
            shape: sample.shape.clone(),
            running_offset_ms: 0,
            last_video_step_ms: 33,
            last_audio_step_ms: 20,
            total_duration_ms: 0,
            cues: Vec::with_capacity(256),
        })
    }

    pub fn shape(&self) -> &CanonicalShape {
        &self.shape
    }

    pub fn append_chunk(&mut self, chunk: &ParsedWebmChunk) -> Result<(), EbmlError> {
        if chunk.clusters.is_empty() {
            return Ok(());
        }

        let v_src = chunk.video_track.track_number;
        let a_src = chunk.audio_track.as_ref().map(|t| t.track_number);
        let scale_ns = chunk.timestamp_scale_ns as i128;

        let scale_to_ms = |ticks: i128| -> i64 {
            if scale_ns == 1_000_000 {
                ticks as i64
            } else {
                let num = ticks * scale_ns;
                if num >= 0 {
                    ((num + 500_000) / 1_000_000) as i64
                } else {
                    ((num - 500_000) / 1_000_000) as i64
                }
            }
        };

        // Determine chunk baseline timestamp (handles non-zero chunk start and
        // rare negative relative block offsets on the first cluster).
        let mut min_any_ts_ms: Option<i64> = None;
        for c in &chunk.clusters {
            let c_ms = scale_to_ms(c.raw_timestamp as i128);
            min_any_ts_ms = Some(min_any_ts_ms.map_or(c_ms, |m| m.min(c_ms)));
            for item in &c.items {
                if let Some((_trk, rel_ticks, _)) = item_block_header(item) {
                    let blk_ms = scale_to_ms(c.raw_timestamp as i128 + rel_ticks as i128);
                    min_any_ts_ms = Some(min_any_ts_ms.map_or(blk_ms, |m| m.min(blk_ms)));
                }
            }
        }
        let base_ms = min_any_ts_ms.unwrap_or(0);

        let mut timing = ChunkTimingTracker::default();
        let mut buf: Vec<u8> = Vec::with_capacity(64 * 1024);

        for c in &chunk.clusters {
            let c_abs_ms = scale_to_ms(c.raw_timestamp as i128);
            let new_cluster_ms = (self.running_offset_ms + (c_abs_ms - base_ms)).max(0) as u64;

            buf.clear();
            encode_element_uint(&mut buf, ID_TIMESTAMP, new_cluster_ms);

            let mut recorded_cluster_cue = false;

            for item in &c.items {
                match item {
                    ClusterItem::SimpleBlock(raw) => {
                        let Ok((src_trk, rel_ticks, flags, hdr_bytes)) = parse_block_header(raw)
                        else {
                            continue;
                        };
                        let Some(dst_trk) = map_track(src_trk, v_src, a_src) else {
                            continue;
                        };

                        let blk_abs_ms = scale_to_ms(c.raw_timestamp as i128 + rel_ticks as i128);
                        let new_blk_ms = self.running_offset_ms + (blk_abs_ms - base_ms);
                        let rel_to_base = (new_blk_ms - self.running_offset_ms).max(0);
                        timing.observe(dst_trk, rel_to_base);

                        let new_rel_ms = (new_blk_ms - new_cluster_ms as i64)
                            .clamp(i16::MIN as i64, i16::MAX as i64);

                        if dst_trk == CANONICAL_VIDEO_TRACK
                            && !recorded_cluster_cue
                            && (flags & 0x80) != 0
                        {
                            let cluster_pos =
                                self.writer.stream_position()? - self.segment_data_start;
                            self.cues.push(CueEntry {
                                time_ms: new_cluster_ms,
                                cluster_segment_offset: cluster_pos,
                            });
                            recorded_cluster_cue = true;
                        }

                        let payload = &raw[hdr_bytes..];
                        if payload.is_empty() {
                            continue;
                        }
                        let rewritten_len = 1 + 2 + 1 + payload.len();
                        encode_id(&mut buf, ID_SIMPLE_BLOCK);
                        encode_vint_size(&mut buf, rewritten_len as u64);
                        buf.push(0x80 | dst_trk);
                        buf.extend_from_slice(&(new_rel_ms as i16).to_be_bytes());
                        buf.push(flags);
                        buf.extend_from_slice(payload);
                    }
                    ClusterItem::BlockGroup(raw) => {
                        let Ok(rewritten_group) = rewrite_block_group(
                            raw,
                            v_src,
                            a_src,
                            c.raw_timestamp,
                            base_ms,
                            self.running_offset_ms,
                            new_cluster_ms,
                            &scale_to_ms,
                            &mut timing,
                            &mut recorded_cluster_cue,
                            || Ok(self.writer.stream_position()? - self.segment_data_start),
                            &mut self.cues,
                            new_cluster_ms,
                        ) else {
                            continue;
                        };
                        if let Some(group_bytes) = rewritten_group {
                            encode_id(&mut buf, ID_BLOCK_GROUP);
                            encode_vint_size(&mut buf, group_bytes.len() as u64);
                            buf.extend_from_slice(&group_bytes);
                        }
                    }
                }
            }

            if buf.is_empty() {
                continue;
            }
            write_id(&mut self.writer, ID_CLUSTER)?;
            let mut size_buf = Vec::with_capacity(8);
            encode_vint_size(&mut size_buf, buf.len() as u64);
            self.writer.write_all(&size_buf)?;
            self.writer.write_all(&buf)?;
        }

        if !timing.video_deltas.is_empty() {
            timing.video_deltas.sort_unstable();
            self.last_video_step_ms =
                timing.video_deltas[timing.video_deltas.len() / 2].clamp(10, 100);
        }
        if !timing.audio_deltas.is_empty() {
            timing.audio_deltas.sort_unstable();
            self.last_audio_step_ms =
                timing.audio_deltas[timing.audio_deltas.len() / 2].clamp(5, 100);
        }

        let video_end = timing
            .video_max_rel_ms
            .map(|m| m + self.last_video_step_ms)
            .unwrap_or(0);
        let audio_end = timing
            .audio_max_rel_ms
            .map(|m| m + self.last_audio_step_ms)
            .unwrap_or(0);
        let chunk_span_ms = video_end.max(audio_end).max(1);
        self.running_offset_ms += chunk_span_ms;
        self.total_duration_ms = self.running_offset_ms as u64;
        Ok(())
    }

    pub fn finish(mut self) -> Result<(W, u64, u64), EbmlError> {
        let cues_pos = self.writer.stream_position()?;
        let cues_segment_offset = cues_pos - self.segment_data_start;
        if !self.cues.is_empty() {
            let cues_bytes = build_cues_element(&self.cues);
            self.writer.write_all(&cues_bytes)?;
        }

        let end_pos = self.writer.stream_position()?;
        let segment_payload_len = end_pos - self.segment_data_start;

        // Patch 8-byte Segment size
        self.writer.seek(SeekFrom::Start(self.segment_size_pos))?;
        self.writer
            .write_all(&encode_fixed_8_size(segment_payload_len))?;

        // Patch Info Duration (f64 ms)
        self.writer.seek(SeekFrom::Start(self.duration_value_pos))?;
        self.writer
            .write_all(&(self.total_duration_ms as f64).to_be_bytes())?;

        // Patch SeekHead + trailing Void inside the reserved 128-byte slot
        let mut seek_entries = vec![
            (ID_INFO, self.info_segment_offset),
            (ID_TRACKS, self.tracks_segment_offset),
        ];
        if !self.cues.is_empty() {
            seek_entries.push((ID_CUES, cues_segment_offset));
        }
        let seek_head = build_seek_head(&seek_entries);
        if seek_head.len() <= SEEKHEAD_RESERVE_BYTES {
            let rem = SEEKHEAD_RESERVE_BYTES - seek_head.len();
            self.writer.seek(SeekFrom::Start(self.segment_data_start))?;
            self.writer.write_all(&seek_head)?;
            if rem >= 2 {
                let pad_payload = rem - 2;
                if pad_payload <= 126 {
                    self.writer
                        .write_all(&[ID_VOID as u8, 0x80 | pad_payload as u8])?;
                    if pad_payload > 0 {
                        self.writer.write_all(&vec![0u8; pad_payload])?;
                    }
                }
            }
        }

        self.writer.seek(SeekFrom::Start(end_pos))?;
        self.writer.flush()?;
        Ok((self.writer, self.total_duration_ms, end_pos))
    }
}

#[allow(clippy::too_many_arguments)]
fn rewrite_block_group<F, G>(
    raw_group: &[u8],
    v_src: u64,
    a_src: Option<u64>,
    c_raw_ts: u64,
    base_ms: i64,
    running_offset_ms: i64,
    new_cluster_ms: u64,
    scale_to_ms: &F,
    timing: &mut ChunkTimingTracker,
    recorded_cluster_cue: &mut bool,
    mut current_cluster_offset: G,
    cues: &mut Vec<CueEntry>,
    cluster_ts_ms: u64,
) -> Result<Option<Vec<u8>>, EbmlError>
where
    F: Fn(i128) -> i64,
    G: FnMut() -> Result<u64, io::Error>,
{
    let mut children: Vec<(u32, &[u8])> = Vec::new();
    let mut has_reference_block = false;
    let mut pos = 0usize;
    while pos < raw_group.len() {
        let (id, _hdr, range) = read_element(raw_group, pos)?;
        if id == ID_REFERENCE_BLOCK {
            has_reference_block = true;
        }
        children.push((id, &raw_group[range.0..range.1]));
        pos = range.1;
    }

    let mut out = Vec::with_capacity(raw_group.len());
    let mut saw_kept_block = false;
    for (id, payload) in children {
        if id == ID_BLOCK {
            let Ok((src_trk, rel_ticks, flags, hdr_bytes)) = parse_block_header(payload) else {
                return Ok(None);
            };
            let Some(dst_trk) = map_track(src_trk, v_src, a_src) else {
                return Ok(None);
            };
            saw_kept_block = true;

            let blk_abs_ms = scale_to_ms(c_raw_ts as i128 + rel_ticks as i128);
            let new_blk_ms = running_offset_ms + (blk_abs_ms - base_ms);
            let rel_to_base = (new_blk_ms - running_offset_ms).max(0);
            timing.observe(dst_trk, rel_to_base);

            let new_rel_ms =
                (new_blk_ms - new_cluster_ms as i64).clamp(i16::MIN as i64, i16::MAX as i64);
            if dst_trk == CANONICAL_VIDEO_TRACK && !*recorded_cluster_cue && !has_reference_block {
                let cluster_pos = current_cluster_offset()?;
                cues.push(CueEntry {
                    time_ms: cluster_ts_ms,
                    cluster_segment_offset: cluster_pos,
                });
                *recorded_cluster_cue = true;
            }

            let frame_bytes = &payload[hdr_bytes..];
            if frame_bytes.is_empty() {
                return Ok(None);
            }
            encode_id(&mut out, ID_BLOCK);
            encode_vint_size(&mut out, (1 + 2 + 1 + frame_bytes.len()) as u64);
            out.push(0x80 | dst_trk);
            out.extend_from_slice(&(new_rel_ms as i16).to_be_bytes());
            out.push(flags);
            out.extend_from_slice(frame_bytes);
        } else if id == ID_DISCARD_PADDING {
            // End-of-chunk encoder trim hints must not sit mid-stream across
            // stitched clusters, where strict decoders treat them as EOF flushes.
        } else {
            encode_id(&mut out, id);
            encode_vint_size(&mut out, payload.len() as u64);
            out.extend_from_slice(payload);
        }
    }

    if !saw_kept_block {
        return Ok(None);
    }
    Ok(Some(out))
}

fn map_track(src: u64, v_src: u64, a_src: Option<u64>) -> Option<u8> {
    if src == v_src {
        Some(CANONICAL_VIDEO_TRACK)
    } else if a_src == Some(src) {
        Some(CANONICAL_AUDIO_TRACK)
    } else {
        None
    }
}

fn item_block_header(item: &ClusterItem) -> Option<(u64, i16, u8)> {
    match item {
        ClusterItem::SimpleBlock(raw) => parse_block_header(raw).ok().map(|(t, r, f, _)| (t, r, f)),
        ClusterItem::BlockGroup(raw) => {
            let mut pos = 0usize;
            while pos < raw.len() {
                if let Ok((id, _hdr, range)) = read_element(raw, pos) {
                    if id == ID_BLOCK {
                        return parse_block_header(&raw[range.0..range.1])
                            .ok()
                            .map(|(t, r, f, _)| (t, r, f));
                    }
                    pos = range.1;
                } else {
                    break;
                }
            }
            None
        }
    }
}

fn parse_block_header(raw: &[u8]) -> Result<(u64, i16, u8, usize), EbmlError> {
    let (track_num, vint_len) = read_vint_value(raw, 0)?;
    if raw.len() < vint_len + 3 {
        return Err(EbmlError::UnexpectedEof);
    }
    let rel_ts = i16::from_be_bytes([raw[vint_len], raw[vint_len + 1]]);
    let flags = raw[vint_len + 2];
    Ok((track_num, rel_ts, flags, vint_len + 3))
}

// ---------- Parsing helpers ----------

fn read_vint_id(data: &[u8], pos: usize) -> Result<(u32, usize), EbmlError> {
    if pos >= data.len() {
        return Err(EbmlError::UnexpectedEof);
    }
    let first = data[pos];
    if first == 0 {
        return Err(EbmlError::InvalidVint);
    }
    let width = first.leading_zeros() as usize + 1;
    if width > 4 || pos + width > data.len() {
        return Err(EbmlError::UnexpectedEof);
    }
    let mut val = 0u32;
    for b in &data[pos..pos + width] {
        val = (val << 8) | (*b as u32);
    }
    Ok((val, width))
}

fn read_vint_value(data: &[u8], pos: usize) -> Result<(u64, usize), EbmlError> {
    read_vint_size(data, pos).map(|(opt, len)| (opt.unwrap_or(u64::MAX), len))
}

fn read_vint_size(data: &[u8], pos: usize) -> Result<(Option<u64>, usize), EbmlError> {
    if pos >= data.len() {
        return Err(EbmlError::UnexpectedEof);
    }
    let first = data[pos];
    if first == 0 {
        return Err(EbmlError::InvalidVint);
    }
    let width = first.leading_zeros() as usize + 1;
    if width > 8 || pos + width > data.len() {
        return Err(EbmlError::UnexpectedEof);
    }
    let mask = if width == 8 {
        0u8
    } else {
        (1u8 << (8 - width)) - 1
    };
    let mut val = (first & mask) as u64;
    for b in &data[pos + 1..pos + width] {
        val = (val << 8) | (*b as u64);
    }
    let all_ones = (1u64 << (7 * width)) - 1;
    if val == all_ones {
        Ok((None, width))
    } else {
        Ok((Some(val), width))
    }
}

fn read_element_header(
    data: &[u8],
    pos: usize,
) -> Result<(u32, usize, Option<usize>, usize), EbmlError> {
    let (id, id_len) = read_vint_id(data, pos)?;
    let (size_opt, sz_len) = read_vint_size(data, pos + id_len)?;
    let val_start = pos + id_len + sz_len;
    let size_usize = size_opt.map(|s| s.min((data.len() - val_start) as u64) as usize);
    Ok((id, id_len + sz_len, size_usize, val_start))
}

fn read_element(data: &[u8], pos: usize) -> Result<(u32, usize, (usize, usize)), EbmlError> {
    let (id, hdr_len, size_opt, val_start) = read_element_header(data, pos)?;
    let val_end = size_opt
        .map(|s| val_start.saturating_add(s).min(data.len()))
        .unwrap_or(data.len());
    Ok((id, hdr_len, (val_start, val_end)))
}

fn read_uint(bytes: &[u8]) -> u64 {
    let mut val = 0u64;
    for &b in bytes.iter().take(8) {
        val = (val << 8) | (b as u64);
    }
    val
}

fn read_float_as_f64_bits(bytes: &[u8]) -> Option<u64> {
    match bytes.len() {
        4 => {
            let f = f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            Some((f as f64).to_bits())
        }
        8 => Some(u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])),
        _ => None,
    }
}

fn parse_ebml_doc_type(payload: &[u8]) -> Result<Option<String>, EbmlError> {
    let mut pos = 0usize;
    let mut doc_type = None;
    while pos < payload.len() {
        let (id, _hdr, range) = read_element(payload, pos)?;
        if id == ID_DOC_TYPE {
            let s = String::from_utf8_lossy(&payload[range.0..range.1])
                .trim_end_matches('\0')
                .to_string();
            doc_type = Some(s);
        }
        pos = range.1;
    }
    Ok(doc_type)
}

fn parse_info_timestamp_scale(payload: &[u8]) -> Result<Option<u64>, EbmlError> {
    let mut pos = 0usize;
    let mut scale = None;
    while pos < payload.len() {
        let (id, _hdr, range) = read_element(payload, pos)?;
        if id == ID_TIMESTAMP_SCALE {
            scale = Some(read_uint(&payload[range.0..range.1]));
        }
        pos = range.1;
    }
    Ok(scale)
}

fn parse_tracks(payload: &[u8]) -> Result<Vec<TrackSpec>, EbmlError> {
    let mut tracks = Vec::new();
    let mut pos = 0usize;
    while pos < payload.len() {
        let (id, _hdr, range) = read_element(payload, pos)?;
        if id == ID_TRACK_ENTRY {
            tracks.push(parse_track_entry(&payload[range.0..range.1])?);
        }
        pos = range.1;
    }
    Ok(tracks)
}

fn parse_track_entry(payload: &[u8]) -> Result<TrackSpec, EbmlError> {
    let mut spec = TrackSpec {
        track_number: 0,
        track_type: 0,
        codec_id: String::new(),
        codec_private: None,
        codec_delay: None,
        seek_pre_roll: None,
        pixel_width: None,
        pixel_height: None,
        sampling_frequency_bits: None,
        channels: None,
    };

    let mut pos = 0usize;
    while pos < payload.len() {
        let (id, _hdr, range) = read_element(payload, pos)?;
        let val = &payload[range.0..range.1];
        match id {
            ID_TRACK_NUMBER => spec.track_number = read_uint(val),
            ID_TRACK_TYPE => spec.track_type = read_uint(val),
            ID_CODEC_ID => {
                spec.codec_id = String::from_utf8_lossy(val)
                    .trim_end_matches('\0')
                    .to_string();
            }
            ID_CODEC_PRIVATE => spec.codec_private = Some(val.to_vec()),
            ID_CODEC_DELAY => spec.codec_delay = Some(read_uint(val)),
            ID_SEEK_PRE_ROLL => spec.seek_pre_roll = Some(read_uint(val)),
            ID_VIDEO => {
                let mut vpos = 0usize;
                while vpos < val.len() {
                    let (vid, _vh, vrange) = read_element(val, vpos)?;
                    let vval = &val[vrange.0..vrange.1];
                    match vid {
                        ID_PIXEL_WIDTH => spec.pixel_width = Some(read_uint(vval)),
                        ID_PIXEL_HEIGHT => spec.pixel_height = Some(read_uint(vval)),
                        ID_ALPHA_MODE => {
                            // Intentionally ignored so WebKit never sees stale AlphaMode=1.
                        }
                        _ => {}
                    }
                    vpos = vrange.1;
                }
            }
            ID_AUDIO => {
                let mut apos = 0usize;
                while apos < val.len() {
                    let (aid, _ah, arange) = read_element(val, apos)?;
                    let aval = &val[arange.0..arange.1];
                    match aid {
                        ID_SAMPLING_FREQUENCY => {
                            spec.sampling_frequency_bits = read_float_as_f64_bits(aval);
                        }
                        ID_CHANNELS => spec.channels = Some(read_uint(aval)),
                        _ => {}
                    }
                    apos = arange.1;
                }
            }
            _ => {}
        }
        pos = range.1;
    }

    Ok(spec)
}

fn is_segment_top_level_id(id: u32) -> bool {
    matches!(
        id,
        ID_EBML
            | ID_SEGMENT
            | ID_SEEK_HEAD
            | ID_INFO
            | ID_TRACKS
            | ID_CLUSTER
            | ID_CUES
            | ID_TAGS
            | ID_ATTACHMENTS
            | ID_CHAPTERS
    )
}

fn parse_cluster(
    seg_slice: &[u8],
    val_start: usize,
    size_opt: Option<usize>,
) -> Result<(ParsedCluster, usize), EbmlError> {
    let limit = size_opt
        .map(|s| val_start.saturating_add(s).min(seg_slice.len()))
        .unwrap_or(seg_slice.len());

    let mut pos = val_start;
    let mut raw_timestamp = 0u64;
    let mut items = Vec::new();

    while pos < limit {
        let Ok((id, _hdr_len, child_size_opt, child_val_start)) =
            read_element_header(seg_slice, pos)
        else {
            break;
        };

        // Unknown-size Cluster terminates as soon as the next top-level Segment
        // element (typically the next Cluster, Cues, or Tags) starts.
        if size_opt.is_none() && is_segment_top_level_id(id) {
            return Ok((
                ParsedCluster {
                    raw_timestamp,
                    items,
                },
                pos,
            ));
        }

        let Some(child_size) = child_size_opt else {
            break;
        };
        let child_end = child_val_start.saturating_add(child_size).min(limit);
        let child_bytes = &seg_slice[child_val_start..child_end];

        match id {
            ID_TIMESTAMP => raw_timestamp = read_uint(child_bytes),
            ID_SIMPLE_BLOCK => items.push(ClusterItem::SimpleBlock(child_bytes.to_vec())),
            ID_BLOCK_GROUP => items.push(ClusterItem::BlockGroup(child_bytes.to_vec())),
            _ => {}
        }
        pos = child_end;
    }

    Ok((
        ParsedCluster {
            raw_timestamp,
            items,
        },
        limit,
    ))
}

// ---------- Encoding helpers ----------

fn encode_id(out: &mut Vec<u8>, id: u32) {
    if id <= 0xFF {
        out.push(id as u8);
    } else if id <= 0xFFFF {
        out.extend_from_slice(&(id as u16).to_be_bytes());
    } else if id <= 0xFF_FFFF {
        let b = id.to_be_bytes();
        out.extend_from_slice(&b[1..4]);
    } else {
        out.extend_from_slice(&id.to_be_bytes());
    }
}

fn write_id<W: Write>(w: &mut W, id: u32) -> io::Result<()> {
    let mut buf = Vec::with_capacity(4);
    encode_id(&mut buf, id);
    w.write_all(&buf)
}

fn encode_vint_size(out: &mut Vec<u8>, size: u64) {
    for width in 1..=8usize {
        let max_val = (1u64 << (7 * width)) - 2; // reserve all-ones as unknown
        if size <= max_val {
            let marker = 1u64 << (7 * width);
            let encoded = marker | size;
            let bytes = encoded.to_be_bytes();
            out.extend_from_slice(&bytes[8 - width..8]);
            return;
        }
    }
    out.extend_from_slice(&encode_fixed_8_size(size));
}

fn encode_fixed_8_size(size: u64) -> [u8; 8] {
    let mut bytes = (size & 0x00FF_FFFF_FFFF_FFFF).to_be_bytes();
    bytes[0] = 0x01;
    bytes
}

fn encode_uint_minimal(val: u64) -> Vec<u8> {
    if val == 0 {
        return vec![0];
    }
    let bytes = val.to_be_bytes();
    let first_nz = bytes.iter().position(|&b| b != 0).unwrap_or(7);
    bytes[first_nz..].to_vec()
}

fn encode_element_bytes(out: &mut Vec<u8>, id: u32, payload: &[u8]) {
    encode_id(out, id);
    encode_vint_size(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

fn encode_element_uint(out: &mut Vec<u8>, id: u32, val: u64) {
    let bytes = encode_uint_minimal(val);
    encode_element_bytes(out, id, &bytes);
}

fn build_ebml_header() -> Vec<u8> {
    let mut body = Vec::with_capacity(64);
    encode_element_uint(&mut body, ID_EBML_VERSION, 1);
    encode_element_uint(&mut body, ID_EBML_READ_VERSION, 1);
    encode_element_uint(&mut body, ID_EBML_MAX_ID_LENGTH, 4);
    encode_element_uint(&mut body, ID_EBML_MAX_SIZE_LENGTH, 8);
    encode_element_bytes(&mut body, ID_DOC_TYPE, b"webm");
    encode_element_uint(&mut body, ID_DOC_TYPE_VERSION, 4);
    encode_element_uint(&mut body, ID_DOC_TYPE_READ_VERSION, 2);

    let mut full = Vec::with_capacity(body.len() + 8);
    encode_element_bytes(&mut full, ID_EBML, &body);
    full
}

fn build_info_element(duration_ms: f64) -> (Vec<u8>, usize) {
    let mut body = Vec::with_capacity(96);
    encode_element_uint(&mut body, ID_TIMESTAMP_SCALE, 1_000_000);
    encode_element_bytes(&mut body, ID_MUXING_APP, b"fastcombine");
    encode_element_bytes(&mut body, ID_WRITING_APP, b"fastcombine");
    encode_id(&mut body, ID_DURATION);
    encode_vint_size(&mut body, 8);
    let dur_rel_in_body = body.len();
    body.extend_from_slice(&duration_ms.to_be_bytes());

    let mut hdr = Vec::with_capacity(8);
    encode_id(&mut hdr, ID_INFO);
    encode_vint_size(&mut hdr, body.len() as u64);
    let dur_rel_total = hdr.len() + dur_rel_in_body;
    hdr.extend_from_slice(&body);
    (hdr, dur_rel_total)
}

fn build_tracks_element(video: &TrackSpec, audio: Option<&TrackSpec>) -> Vec<u8> {
    let mut body = Vec::with_capacity(256);

    // Canonical video track (TrackNumber = 1, AlphaMode intentionally omitted)
    let mut v_body = Vec::with_capacity(96);
    encode_element_uint(&mut v_body, ID_TRACK_NUMBER, CANONICAL_VIDEO_TRACK as u64);
    encode_element_uint(&mut v_body, ID_TRACK_UID, 1);
    encode_element_uint(&mut v_body, ID_TRACK_TYPE, TRACK_TYPE_VIDEO);
    encode_element_bytes(&mut v_body, ID_CODEC_ID, video.codec_id.as_bytes());
    if let Some(cp) = &video.codec_private {
        encode_element_bytes(&mut v_body, ID_CODEC_PRIVATE, cp);
    }
    let mut v_geo = Vec::with_capacity(24);
    if let Some(w) = video.pixel_width {
        encode_element_uint(&mut v_geo, ID_PIXEL_WIDTH, w);
    }
    if let Some(h) = video.pixel_height {
        encode_element_uint(&mut v_geo, ID_PIXEL_HEIGHT, h);
    }
    encode_element_bytes(&mut v_body, ID_VIDEO, &v_geo);
    encode_element_bytes(&mut body, ID_TRACK_ENTRY, &v_body);

    // Canonical audio track (TrackNumber = 2)
    if let Some(a) = audio {
        let mut a_body = Vec::with_capacity(96);
        encode_element_uint(&mut a_body, ID_TRACK_NUMBER, CANONICAL_AUDIO_TRACK as u64);
        encode_element_uint(&mut a_body, ID_TRACK_UID, 2);
        encode_element_uint(&mut a_body, ID_TRACK_TYPE, TRACK_TYPE_AUDIO);
        encode_element_bytes(&mut a_body, ID_CODEC_ID, a.codec_id.as_bytes());
        if let Some(cp) = &a.codec_private {
            encode_element_bytes(&mut a_body, ID_CODEC_PRIVATE, cp);
        }
        if let Some(cd) = a.codec_delay {
            encode_element_uint(&mut a_body, ID_CODEC_DELAY, cd);
        }
        if let Some(spr) = a.seek_pre_roll {
            encode_element_uint(&mut a_body, ID_SEEK_PRE_ROLL, spr);
        }
        let mut a_fmt = Vec::with_capacity(24);
        let freq = a
            .sampling_frequency_bits
            .map(f64::from_bits)
            .unwrap_or(48_000.0);
        encode_element_bytes(&mut a_fmt, ID_SAMPLING_FREQUENCY, &freq.to_be_bytes());
        encode_element_uint(&mut a_fmt, ID_CHANNELS, a.channels.unwrap_or(1));
        encode_element_bytes(&mut a_body, ID_AUDIO, &a_fmt);
        encode_element_bytes(&mut body, ID_TRACK_ENTRY, &a_body);
    }

    let mut out = Vec::with_capacity(body.len() + 8);
    encode_element_bytes(&mut out, ID_TRACKS, &body);
    out
}

fn build_cues_element(cues: &[CueEntry]) -> Vec<u8> {
    let mut body = Vec::with_capacity(cues.len() * 20);
    for cue in cues {
        let mut pos_body = Vec::with_capacity(16);
        encode_element_uint(&mut pos_body, ID_CUE_TRACK, CANONICAL_VIDEO_TRACK as u64);
        encode_element_uint(
            &mut pos_body,
            ID_CUE_CLUSTER_POSITION,
            cue.cluster_segment_offset,
        );

        let mut pt_body = Vec::with_capacity(24);
        encode_element_uint(&mut pt_body, ID_CUE_TIME, cue.time_ms);
        encode_element_bytes(&mut pt_body, ID_CUE_TRACK_POSITIONS, &pos_body);
        encode_element_bytes(&mut body, ID_CUE_POINT, &pt_body);
    }
    let mut out = Vec::with_capacity(body.len() + 8);
    encode_element_bytes(&mut out, ID_CUES, &body);
    out
}

fn build_seek_head(entries: &[(u32, u64)]) -> Vec<u8> {
    let mut body = Vec::with_capacity(entries.len() * 20);
    for &(id, offset) in entries {
        let mut id_bytes = Vec::with_capacity(4);
        encode_id(&mut id_bytes, id);

        let mut seek_body = Vec::with_capacity(16);
        encode_element_bytes(&mut seek_body, ID_SEEK_ID, &id_bytes);
        encode_element_uint(&mut seek_body, ID_SEEK_POSITION, offset);
        encode_element_bytes(&mut body, ID_SEEK, &seek_body);
    }
    let mut out = Vec::with_capacity(body.len() + 8);
    encode_element_bytes(&mut out, ID_SEEK_HEAD, &body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn sample_chunk(v_num: u64, a_num: u64, base_ts: u64) -> ParsedWebmChunk {
        let video = TrackSpec {
            track_number: v_num,
            track_type: TRACK_TYPE_VIDEO,
            codec_id: "V_VP8".to_string(),
            codec_private: None,
            codec_delay: None,
            seek_pre_roll: None,
            pixel_width: Some(640),
            pixel_height: Some(360),
            sampling_frequency_bits: None,
            channels: None,
        };
        let audio = TrackSpec {
            track_number: a_num,
            track_type: TRACK_TYPE_AUDIO,
            codec_id: "A_OPUS".to_string(),
            codec_private: Some(b"OpusHead\x01\x01\x38\x01\x80\xbb\x00\x00\x00\x00\x00".to_vec()),
            codec_delay: Some(6_500_000),
            seek_pre_roll: Some(80_000_000),
            pixel_width: None,
            pixel_height: None,
            sampling_frequency_bits: Some(48_000.0f64.to_bits()),
            channels: Some(1),
        };
        let shape = CanonicalShape {
            video_codec_id: "V_VP8".to_string(),
            pixel_width: 640,
            pixel_height: 360,
            video_codec_private: None,
            audio: Some(AudioShape {
                codec_id: "A_OPUS".to_string(),
                sampling_frequency_bits: 48_000.0f64.to_bits(),
                channels: 1,
                codec_private: audio.codec_private.clone(),
                codec_delay: Some(6_500_000),
                seek_pre_roll: Some(80_000_000),
            }),
        };

        let make_block = |trk: u64, rel: i16, key: bool| -> ClusterItem {
            let mut b = vec![0x80 | trk as u8];
            b.extend_from_slice(&rel.to_be_bytes());
            b.push(if key { 0x80 } else { 0x00 });
            b.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
            ClusterItem::SimpleBlock(b)
        };

        ParsedWebmChunk {
            doc_type: "webm".to_string(),
            timestamp_scale_ns: 1_000_000,
            video_track: video,
            audio_track: Some(audio),
            shape,
            clusters: vec![ParsedCluster {
                raw_timestamp: base_ts,
                items: vec![
                    make_block(a_num, -4, false), // negative relative ts
                    make_block(v_num, 0, true),
                    make_block(v_num, 33, false),
                    make_block(a_num, 60, false),
                ],
            }],
        }
    }

    #[test]
    fn vint_unknown_size_and_minimal_roundtrip() {
        let (sz, w) = read_vint_size(&[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF], 0).unwrap();
        assert_eq!(sz, None);
        assert_eq!(w, 8);

        let mut buf = Vec::new();
        encode_vint_size(&mut buf, 125);
        assert_eq!(buf, vec![0xFD]);
        assert_eq!(read_vint_size(&buf, 0).unwrap(), (Some(125), 1));

        buf.clear();
        encode_vint_size(&mut buf, 50_000);
        assert_eq!(read_vint_size(&buf, 0).unwrap(), (Some(50_000), 3));
    }

    #[test]
    fn canonical_stitch_remaps_tracks_and_rebases_timestamps() {
        let c1 = sample_chunk(1, 2, 0);
        let c2 = sample_chunk(2, 1, 5000); // swapped track numbers & shifted cluster ts

        let cursor = Cursor::new(Vec::new());
        let mut writer = WebmStitchWriter::create(cursor, &c1).unwrap();
        writer.append_chunk(&c1).unwrap();
        writer.append_chunk(&c2).unwrap();
        let (cursor, dur_ms, _bytes) = writer.finish().unwrap();
        assert!(dur_ms >= 120);

        let stitched = ParsedWebmChunk::parse(&cursor.into_inner()).unwrap();
        assert_eq!(stitched.video_track.track_number, 1);
        assert_eq!(stitched.audio_track.as_ref().unwrap().track_number, 2);
        assert_eq!(stitched.clusters.len(), 2);
        assert!(stitched.clusters[1].raw_timestamp > stitched.clusters[0].raw_timestamp);

        // Verify all video blocks inside cluster 1 and 2 mapped to track 1
        for cl in &stitched.clusters {
            for item in &cl.items {
                if let Some((trk, rel, _)) = item_block_header(item) {
                    assert!(trk == 1 || trk == 2);
                    assert!((cl.raw_timestamp as i64) + (rel as i64) >= 0);
                }
            }
        }
    }
}
