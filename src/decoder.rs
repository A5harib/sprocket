use crate::scene::Scene;

use anyhow::{Context, Result};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};

pub struct ClipFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Pixel layout a decoder hands back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixFmt {
    Rgba,
    /// Planar Y, U, V at full resolution.
    Yuv444,
    /// Planar Y at full resolution, U and V at half width and height.
    Yuv420,
}

impl PixFmt {
    pub fn frame_bytes(self, w: u32, h: u32) -> usize {
        let (w, h) = (w as usize, h as usize);
        match self {
            PixFmt::Rgba => w * h * 4,
            PixFmt::Yuv444 => w * h * 3,
            PixFmt::Yuv420 => w * h + 2 * (w / 2) * (h / 2),
        }
    }
    fn ffmpeg_name(self) -> &'static str {
        match self {
            PixFmt::Rgba => "rgba",
            PixFmt::Yuv444 => "yuv444p",
            PixFmt::Yuv420 => "yuv420p",
        }
    }
}

/// How to turn a planar frame back into RGB, from the clip's own tags.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorInfo {
    /// Luma weights (kr, kb).
    pub kr: f32,
    pub kb: f32,
    pub full_range: bool,
}

/// One decoded frame.
pub struct VideoFrame<'a> {
    pub width: u32,
    pub height: u32,
    pub fmt: PixFmt,
    pub color: ColorInfo,
    pub data: &'a [u8],
}

struct ClipWindow {
    path: PathBuf,
    width: u32,
    height: u32,
    fmt: PixFmt,
    color: ColorInfo,
    first_frame: u32,
    last_frame: u32,
    /// Clip time (seconds) shown at `first_frame`.
    start_sec: f64,
}

/// A clip to decode for output frames `first_frame..=last_frame`, starting at `start_sec`
/// into the file.
pub struct WindowSpec {
    pub key: String,
    pub path: PathBuf,
    pub first_frame: u32,
    pub last_frame: u32,
    pub start_sec: f64,
}

struct ActiveDecoder {
    width: u32,
    height: u32,
    fmt: PixFmt,
    color: ColorInfo,
    next_frame_idx: u32,
    rx: Receiver<Vec<u8>>,
    /// Spent frame buffers go back to the reader thread so it doesn't allocate per frame.
    recycle: SyncSender<Vec<u8>>,
    last_rgba: Option<Vec<u8>>,
    _reader: JoinHandle<()>,
    child: Child,
}

impl ActiveDecoder {
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        path: &Path,
        width: u32,
        height: u32,
        fmt: PixFmt,
        color: ColorInfo,
        start_frame: u32,
        start_sec: f64,
        count: u32,
        fps: u32,
    ) -> Result<Self> {
        let start_sec = start_sec.max(0.0);
        let mut child = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                &format!("{:.6}", start_sec),
                "-i",
            ])
            .arg(path)
            .args([
                "-vf",
                &format!("fps={}", fps),
                "-frames:v",
                &count.to_string(),
                "-f",
                "rawvideo",
                "-pix_fmt",
                fmt.ffmpeg_name(),
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("failed to spawn ffmpeg decoder for {}", path.display()))?;

        let mut stdout = child.stdout.take().context("missing decoder stdout")?;
        let frame_bytes = fmt.frame_bytes(width, height);
        // A short bounded queue keeps RAM low while letting ffmpeg decode a few frames ahead.
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(4);
        let (recycle, recycled) = mpsc::sync_channel::<Vec<u8>>(8);
        let reader = thread::spawn(move || {
            for _ in 0..count {
                let mut buf = match recycled.try_recv() {
                    Ok(b) if b.len() == frame_bytes => b,
                    _ => vec![0u8; frame_bytes],
                };
                if stdout.read_exact(&mut buf).is_err() {
                    break;
                }
                if tx.send(buf).is_err() {
                    break;
                }
            }
        });

        Ok(Self {
            width,
            height,
            fmt,
            color,
            next_frame_idx: start_frame,
            rx,
            recycle,
            last_rgba: None,
            _reader: reader,
            child,
        })
    }

    fn advance_to(&mut self, frame_idx: u32) -> Option<&[u8]> {
        while self.next_frame_idx <= frame_idx {
            match self.rx.recv() {
                Ok(buf) => {
                    if let Some(old) = self.last_rgba.replace(buf) {
                        let _ = self.recycle.try_send(old);
                    }
                    self.next_frame_idx += 1;
                }
                Err(_) => break,
            }
        }
        self.last_rgba.as_deref()
    }
}

impl Drop for ActiveDecoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Manages windowed on-demand decoding across all clips in a scene.
/// Only keeps 1 to `max_concurrent` ffmpeg decoders alive at a time.
pub struct ClipPool {
    fps: u32,
    /// Ask ffmpeg for the clip's own planar YUV layout (no colour conversion on the CPU).
    planar: bool,
    max_concurrent: usize,
    windows: HashMap<String, ClipWindow>,
    active: HashMap<String, ActiveDecoder>,
    posters: HashMap<String, ClipFrame>,
}

impl ClipPool {
    pub fn new(scene: &Scene, assets_dir: &Path, max_concurrent: usize) -> Result<Self> {
        let total = scene.total_frames();
        let mut ranges: HashMap<String, (u32, u32, PathBuf)> = HashMap::new();

        for tile in &scene.feed.tiles {
            let Some(ref rel_video) = tile.video else {
                continue;
            };
            let mut first: Option<u32> = None;
            let mut last: u32 = 0;
            for f in 0..total {
                let t = f as f64 / scene.fps as f64;
                if scene.is_tile_visible(tile, t) {
                    if first.is_none() {
                        first = Some(f);
                    }
                    last = f;
                }
            }
            if let Some(f0) = first {
                let path = assets_dir.join(rel_video);
                ranges
                    .entry(tile.id.clone())
                    .and_modify(|e| {
                        e.0 = e.0.min(f0);
                        e.1 = e.1.max(last);
                    })
                    .or_insert((f0, last, path));
            }
        }

        let specs = ranges
            .into_iter()
            .map(|(id, (f0, f1, p))| WindowSpec {
                key: id,
                path: p,
                first_frame: f0,
                last_frame: f1,
                start_sec: f0 as f64 / scene.fps as f64,
            })
            .collect();
        Ok(Self::from_windows(scene.fps, max_concurrent, specs, false))
    }

    /// Build a pool from explicit windows (graph scenes).
    pub fn from_windows(fps: u32, max_concurrent: usize, specs: Vec<WindowSpec>, planar: bool) -> Self {
        // Probe clip dimensions in parallel (drops startup latency from ~1.5s to ~0.15s)
        let probed: Vec<(String, ClipWindow)> = thread::scope(|scope| {
            let handles: Vec<_> = specs
                .into_iter()
                .map(|s| {
                    scope.spawn(move || {
                        let probe = probe_stream(&s.path);
                        let (width, height) = probe.as_ref().map(|p| (p.width, p.height)).unwrap_or((720, 1280));
                        let fmt = match probe.as_ref().map(|p| p.pix_fmt.as_str()) {
                            Some("yuv444p") | Some("yuvj444p") if planar => PixFmt::Yuv444,
                            Some("yuv420p") | Some("yuvj420p") if planar && width % 2 == 0 && height % 2 == 0 => {
                                PixFmt::Yuv420
                            }
                            _ => PixFmt::Rgba,
                        };
                        let color = probe.as_ref().map(|p| p.color()).unwrap_or(ColorInfo {
                            kr: 0.299,
                            kb: 0.114,
                            full_range: false,
                        });
                        (
                            s.key,
                            ClipWindow {
                                path: s.path,
                                width,
                                height,
                                fmt,
                                color,
                                first_frame: s.first_frame,
                                last_frame: s.last_frame,
                                start_sec: s.start_sec,
                            },
                        )
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        let windows: HashMap<String, ClipWindow> = probed.into_iter().collect();

        Self {
            fps,
            planar,
            max_concurrent,
            windows,
            active: HashMap::new(),
            posters: HashMap::new(),
        }
    }

    /// Retire clips that have scrolled out and pre-spawn clips entering within 2 frames.
    pub fn prepare_frame(&mut self, frame_idx: u32) -> Result<()> {
        let to_drop: Vec<String> = self
            .active
            .keys()
            .filter(|id| {
                self.windows
                    .get(*id)
                    .map(|w| frame_idx > w.last_frame)
                    .unwrap_or(true)
            })
            .cloned()
            .collect();
        for id in to_drop {
            self.active.remove(&id);
        }

        // Spawn clips whose visibility starts within the next 2 frames
        let lookahead = frame_idx + 2;
        let mut candidates: Vec<(&String, &ClipWindow)> = self
            .windows
            .iter()
            .filter(|(id, w)| {
                !self.active.contains_key(*id)
                    && w.first_frame <= lookahead
                    && frame_idx <= w.last_frame
            })
            .collect();
        candidates.sort_by_key(|(_, w)| w.first_frame);

        for (id, w) in candidates {
            if self.active.len() >= self.max_concurrent {
                break;
            }
            let count = (w.last_frame - w.first_frame + 1).max(1);
            let dec = ActiveDecoder::spawn(
                &w.path,
                w.width,
                w.height,
                w.fmt,
                w.color,
                w.first_frame,
                w.start_sec,
                count,
                self.fps,
            )?;
            self.active.insert(id.clone(), dec);
        }
        Ok(())
    }

    /// The decoded frame for `key` at `frame_idx`, if its decoder is running.
    pub fn video_frame(&mut self, key: &str, frame_idx: u32) -> Option<VideoFrame<'_>> {
        let dec = self.active.get_mut(key)?;
        let (width, height, fmt, color) = (dec.width, dec.height, dec.fmt, dec.color);
        dec.advance_to(frame_idx).map(|data| VideoFrame { width, height, fmt, color, data })
    }

    #[allow(dead_code)]
    pub fn planar(&self) -> bool {
        self.planar
    }

    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    /// Fetch the RGBA frame for `tile_id` at `frame_idx`, or fall back to its poster image.
    pub fn get_frame<'a>(
        &'a mut self,
        tile_id: &str,
        poster_path: &Path,
        is_video: bool,
        frame_idx: u32,
    ) -> Result<(u32, u32, &'a [u8])> {
        if is_video {
            if let Some(dec) = self.active.get_mut(tile_id) {
                let w = dec.width;
                let h = dec.height;
                if let Some(rgba) = dec.advance_to(frame_idx) {
                    return Ok((w, h, rgba));
                }
            }
        }
        let key = poster_path.to_string_lossy().to_string();
        if !self.posters.contains_key(&key) {
            let img = image::open(poster_path)
                .with_context(|| format!("failed to load poster {}", poster_path.display()))?
                .to_rgba8();
            let (w, h) = img.dimensions();
            self.posters.insert(
                key.clone(),
                ClipFrame {
                    width: w,
                    height: h,
                    rgba: img.into_raw(),
                },
            );
        }
        let p = &self.posters[&key];
        Ok((p.width, p.height, &p.rgba))
    }
}

struct StreamProbe {
    width: u32,
    height: u32,
    pix_fmt: String,
    color_space: String,
    color_range: String,
}

impl StreamProbe {
    /// The matrix ffmpeg itself would use to convert this stream to RGB.
    fn color(&self) -> ColorInfo {
        let (kr, kb) = match self.color_space.as_str() {
            "bt709" => (0.2126, 0.0722),
            "bt2020nc" | "bt2020c" => (0.2627, 0.0593),
            "smpte240m" => (0.212, 0.087),
            "fcc" => (0.30, 0.11),
            _ => (0.299, 0.114),
        };
        let full_range = self.color_range == "pc" || self.pix_fmt.starts_with("yuvj");
        ColorInfo { kr, kb, full_range }
    }
}

fn probe_stream(path: &Path) -> Option<StreamProbe> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,pix_fmt,color_space,color_range",
            "-of",
            "default=nw=0",
        ])
        .arg(path)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let field = |k: &str| {
        text.lines()
            .find_map(|l| l.trim().strip_prefix(k).and_then(|r| r.strip_prefix('=')))
            .unwrap_or("")
            .to_string()
    };
    Some(StreamProbe {
        width: field("width").parse().ok()?,
        height: field("height").parse().ok()?,
        pix_fmt: field("pix_fmt"),
        color_space: field("color_space"),
        color_range: field("color_range"),
    })
}
