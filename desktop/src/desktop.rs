//! 启动 Windows 系统回环识别悬浮窗，并连接 Python 启动器提供的 API。

mod loopback;

use std::{env, error::Error, io, sync::Arc};

use tauri::{LogicalPosition, RunEvent, State, WebviewUrl, WebviewWindowBuilder};

use loopback::{Capture, Snapshot};

#[tauri::command]
fn capture_snapshot(capture: State<'_, Arc<Capture>>) -> Snapshot {
    capture.snapshot()
}

#[tauri::command]
fn set_capture_active(capture: State<'_, Arc<Capture>>, active: bool) -> Snapshot {
    capture.set_active(active)
}

fn main() -> Result<(), Box<dyn Error>> {
    let port: u16 = env::var("DATA_INTELLIGENCE_DESKTOP_PORT")
        .map_err(|_| io::Error::other("请使用 uv run -m main 启动悬浮窗"))?
        .parse()?;
    let capture = Capture::launch(format!("http://127.0.0.1:{port}"))?;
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
        }
    });
    Ok(())
}
