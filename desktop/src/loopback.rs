//! 从系统播放设备读取 PCM，并在独立线程中向本地模型提交滚动窗口。

use std::{
    collections::VecDeque,
    error::Error,
    io,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, SyncSender},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};

type WorkerError = Box<dyn Error>;

#[derive(Deserialize)]
struct AudioSettings {
    sample_rate_hz: usize,
    window_ms: u32,
    hop_ms: u32,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Snapshot {
    state: String,
    speaker_en: Option<String>,
    speaker_name: Option<String>,
    confidence: Option<f32>,
    model_run: Option<String>,
    detail: Option<String>,
}

impl Snapshot {
    fn status(state: &str) -> Self {
        Self {
            state: state.into(),
            speaker_en: None,
            speaker_name: None,
            confidence: None,
            model_run: None,
            detail: None,
        }
    }

    fn failure(detail: &str) -> Self {
        Self {
            detail: Some(detail.into()),
            ..Self::status("error")
        }
    }
}

struct Listening {
    active: bool,
    epoch: u64,
    snapshot: Snapshot,
}

pub struct Capture {
    listening: Mutex<Listening>,
    stop: AtomicBool,
}

impl Capture {
    pub fn launch(origin: String) -> Result<Arc<Self>, WorkerError> {
        let http = Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(12))
            .build()?;
        let url = format!("{origin}/api/speaker/live");
        let settings = http
            .get(format!("{url}/settings"))
            .send()?
            .error_for_status()?
            .json::<AudioSettings>()?;
        let capture = Arc::new(Self {
            listening: Mutex::new(Listening {
                active: true,
                epoch: 0,
                snapshot: Snapshot::status("listening"),
            }),
            stop: AtomicBool::new(false),
        });
        let (sender, receiver) = mpsc::sync_channel::<(u64, Vec<u8>)>(1);

        // GPU 推理的等待时间不阻塞采集，窗口队列只保留一个待处理请求。
        let scorer = capture.clone();
        thread::spawn(move || {
            while let Ok((epoch, audio)) = receiver.recv() {
                if !scorer.accepts(epoch) {
                    continue;
                }
                let result = http
                    .post(&url)
                    .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
                    .body(audio)
                    .send()
                    .and_then(|response| response.error_for_status())
                    .and_then(|response| response.json::<Snapshot>());
                let snapshot = result.unwrap_or_else(|error| {
                    eprintln!("实时识别请求失败：{error}");
                    Snapshot::failure("本地模型暂不可用")
                });
                scorer.publish(epoch, snapshot);
            }
        });

        let recorder = capture.clone();
        thread::spawn(move || {
            while !recorder.stop.load(Ordering::Relaxed) {
                if let Some(epoch) = recorder.active_epoch() {
                    if let Err(error) = record_device(&settings, &recorder, epoch, &sender) {
                        eprintln!("系统音频采集失败：{error}");
                        recorder.publish(epoch, Snapshot::failure("无法读取默认播放设备"));
                        thread::sleep(Duration::from_millis(600));
                    }
                } else {
                    thread::sleep(Duration::from_millis(80));
                }
            }
        });
        Ok(capture)
    }

    pub fn snapshot(&self) -> Snapshot {
        self.listening.lock().unwrap().snapshot.clone()
    }

    pub fn set_active(&self, active: bool) -> Snapshot {
        let mut listening = self.listening.lock().unwrap();
        if listening.active != active {
            listening.epoch += 1;
            listening.active = active;
            listening.snapshot = Snapshot::status(if active { "listening" } else { "paused" });
        }
        listening.snapshot.clone()
    }

    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    fn active_epoch(&self) -> Option<u64> {
        let listening = self.listening.lock().unwrap();
        listening.active.then_some(listening.epoch)
    }

    fn accepts(&self, epoch: u64) -> bool {
        !self.stop.load(Ordering::Relaxed) && self.active_epoch() == Some(epoch)
    }

    fn publish(&self, epoch: u64, snapshot: Snapshot) {
        let mut listening = self.listening.lock().unwrap();
        if listening.active && listening.epoch == epoch {
            listening.snapshot = snapshot;
        }
    }
}

#[cfg(windows)]
fn record_device(
    settings: &AudioSettings,
    capture: &Capture,
    epoch: u64,
    sender: &SyncSender<(u64, Vec<u8>)>,
) -> Result<(), WorkerError> {
    use wasapi::{DeviceEnumerator, Direction, SampleType, StreamMode, WaveFormat};

    // 回环采集从默认播放端点获取声音，初始化方向仍为 Capture。
    wasapi::initialize_mta().ok()?;
    struct Com;
    impl Drop for Com {
        fn drop(&mut self) {
            wasapi::deinitialize();
        }
    }
    let _com = Com;
    let enumerator = DeviceEnumerator::new()?;
    let endpoint = enumerator.get_default_device(Direction::Render)?;
    let mut stream = endpoint.get_iaudioclient()?;
    let format = WaveFormat::new(
        16,
        16,
        SampleType::Int,
        settings.sample_rate_hz,
        1,
        Some(wasapi::SPEAKER_FRONT_CENTER),
    );
    let mode = StreamMode::EventsShared {
        autoconvert: true,
        buffer_duration_hns: 2_000_000,
    };
    stream.initialize_client(&format, Direction::Capture, mode, None)?;
    let event = stream.set_get_eventhandle()?;
    let reader = stream.get_audiocaptureclient()?;
    let bytes_for = |ms: u32| (settings.sample_rate_hz * ms as usize / 1000) * 2;
    let window = bytes_for(settings.window_ms);
    let hop = bytes_for(settings.hop_ms);
    if window == 0 || hop == 0 || hop > window {
        return Err(io::Error::other("API 返回了无效的音频窗口").into());
    }
    let mut audio = VecDeque::with_capacity(window + hop);
    let mut new_bytes = 0;
    let mut last_packet = Instant::now();
    stream.start_stream()?;
    capture.publish(epoch, Snapshot::status("listening"));
    while capture.accepts(epoch) {
        while reader.get_next_packet_size()?.unwrap_or(0) > 0 {
            let before = audio.len();
            reader.read_from_device_to_deque(&mut audio)?;
            new_bytes += audio.len() - before;
            last_packet = Instant::now();
        }
        if audio.len() > window {
            audio.drain(..audio.len() - window);
        }
        if audio.len() == window && new_bytes >= hop {
            let _ = sender.try_send((epoch, audio.iter().copied().collect()));
            new_bytes = 0;
        }
        if last_packet.elapsed() > Duration::from_millis(800) {
            audio.clear();
            new_bytes = 0;
            capture.publish(epoch, Snapshot::status("listening"));
        }
        let _ = event.wait_for_event(100);
    }
    stream.stop_stream()?;
    Ok(())
}

#[cfg(not(windows))]
fn record_device(
    _settings: &AudioSettings,
    _capture: &Capture,
    _epoch: u64,
    _sender: &SyncSender<(u64, Vec<u8>)>,
) -> Result<(), WorkerError> {
    Err(io::Error::other("系统音频回环采集需要 Windows").into())
}
