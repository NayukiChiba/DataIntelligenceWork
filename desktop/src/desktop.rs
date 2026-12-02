//! 启动本地模型服务和 Windows 系统回环识别悬浮窗。

mod loopback;

use std::{
    error::Error,
    io::{self, Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use tauri::{LogicalPosition, RunEvent, State, WebviewUrl, WebviewWindowBuilder};

use loopback::{Capture, Snapshot};

struct LocalBackend {
    child: Child,
    address: SocketAddr,
}

impl LocalBackend {
    fn start(root: &Path) -> io::Result<Self> {
        let python = virtualenv_python(root);
        if !python.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "项目 Python 环境未准备，请在根目录运行 uv sync --locked",
            ));
        }
        // 桌面进程独占临时端口，避免和正在运行的 Web 实例争用默认端口。
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let address = listener.local_addr()?;
        drop(listener);

        let mut command = Command::new(python);
        command
            .current_dir(root)
            .args(["-m", "main", "--host", "127.0.0.1", "--port"])
            .arg(address.port().to_string())
            .stdin(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            command.creation_flags(CREATE_NO_WINDOW);
        }

        let mut backend = Self {
            child: command.spawn()?,
            address,
        };
        backend.wait_until_ready()?;
        Ok(backend)
    }

    fn wait_until_ready(&mut self) -> io::Result<()> {
        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            if let Some(status) = self.child.try_wait()? {
                return Err(io::Error::other(format!(
                    "本地模型服务提前退出（{status}）"
                )));
            }
            if check_health(self.address).unwrap_or(false) {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(100));
        }
        Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "等待本地模型服务启动超时",
        ))
    }

    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for LocalBackend {
    fn drop(&mut self) {
        self.stop();
    }
}

fn virtualenv_python(root: &Path) -> PathBuf {
    let relative = if cfg!(windows) {
        ".venv/Scripts/python.exe"
    } else {
        ".venv/bin/python"
    };
    root.join(relative)
}

fn check_health(address: SocketAddr) -> io::Result<bool> {
    let timeout = Duration::from_millis(250);
    let mut stream = TcpStream::connect_timeout(&address, timeout)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    stream.write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\n\r\n")?;
    let mut response = String::new();
    stream.take(2048).read_to_string(&mut response)?;
    Ok(response.starts_with("HTTP/1.1 200 ") && response.ends_with(r#"{"status":"ok"}"#))
}

#[tauri::command]
fn capture_snapshot(capture: State<'_, Arc<Capture>>) -> Snapshot {
    capture.snapshot()
}

#[tauri::command]
fn set_capture_active(capture: State<'_, Arc<Capture>>, active: bool) -> Snapshot {
    capture.set_active(active)
}

fn main() -> Result<(), Box<dyn Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .ok_or_else(|| io::Error::other("无法定位项目根目录"))?;
    let mut backend = LocalBackend::start(root)?;
    let capture = Capture::launch(format!("http://{}", backend.address))?;
    let app = tauri::Builder::default()
        .manage(capture.clone())
        .invoke_handler(tauri::generate_handler![
            capture_snapshot,
            set_capture_active
        ])
        .setup(|app| {
            let window =
                WebviewWindowBuilder::new(app, "overlay", WebviewUrl::App("index.html".into()))
                    .title("剧情声纹 · 实时识别")
                    .inner_size(408.0, 176.0)
                    .resizable(false)
                    .decorations(false)
                    .always_on_top(true)
                    .skip_taskbar(true)
                    .visible(false)
                    .build()?;
            if let Some(monitor) = window.primary_monitor()? {
                let scale = monitor.scale_factor();
                let origin = monitor.position().to_logical::<f64>(scale);
                let width = monitor.size().to_logical::<f64>(scale).width;
                window.set_position(LogicalPosition::new(
                    origin.x + (width - 428.0).max(0.0),
                    origin.y + 30.0,
                ))?;
            }
            window.show()?;
            Ok(())
        })
        .build(tauri::generate_context!())?;
    app.run(move |_, event| {
        if matches!(event, RunEvent::Exit) {
            capture.shutdown();
            backend.stop();
        }
    });
    Ok(())
}
