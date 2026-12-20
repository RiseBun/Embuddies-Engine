use super::{Studio, R};
use serde_json::Value;
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

fn request(stream: &TcpStream, host: &str, app: &Mutex<Studio>) -> R<(&'static str, Vec<u8>)> {
    let mut r = BufReader::new(stream);
    let mut header = r.by_ref().take(8192);
    let mut line = String::new();
    header.read_line(&mut line)?;
    let mut tokens = line.split_ascii_whitespace();
    let method = tokens.next().ok_or("method")?;
    let path = tokens.next().ok_or("path")?;
    if tokens.next() != Some("HTTP/1.1") || tokens.next().is_some() {
        return Err("invalid request".into());
    }
    let mut valid = false;
    let mut control = false;
    let mut rejected = None;
    let mut size = None;
    loop {
        let mut s = String::new();
        if header.read_line(&mut s)? == 0 {
            return Err("invalid header".into());
        }
        if s == "\r\n" {
            break;
        }
        let (name, v) = s.split_once(':').ok_or("bad header")?;
        let value = v.trim();
        match name.to_ascii_lowercase().as_str() {
            "host" => {
                if valid || value != host {
                    return Err("host rejected".into());
                }
                valid = true;
            }
            "origin" if value != format!("http://{host}") => rejected = Some("origin rejected"),
            "sec-fetch-site" if value == "cross-site" => rejected = Some("cross-site request"),
            "transfer-encoding" => return Err("unsupported encoding".into()),
            "content-length" => {
                if size.is_some() {
                    return Err("duplicate length".into());
                }
                size = Some(value.parse::<usize>()?)
            }
            "x-emb-studio" if value == "1" => control = true,
            _ => {}
        }
    }
    if !valid {
        return Err("missing host".into());
    }
    // Drain a bounded POST before replying. On Windows closing with unread
    // body bytes can reset the connection and discard the rejection response.
    let mut raw = Vec::new();
    if method == "POST" {
        raw.resize(
            size.filter(|x| *x <= 1024 * 1024)
                .ok_or("invalid request size")?,
            0,
        );
        r.read_exact(&mut raw)?;
    }
    if let Some(reason) = rejected {
        return Err(reason.into());
    }
    if method == "GET" {
        return Ok(match path {
            "/" => (
                "text/html; charset=utf-8",
                include_bytes!("index.html").to_vec(),
            ),
            "/studio.js" => (
                "text/javascript; charset=utf-8",
                include_bytes!("studio.js").to_vec(),
            ),
            "/favicon.ico"=>("image/svg+xml",br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><path fill="teal" d="M16 1 30 9V24L16 31 2 24V9Z"/></svg>"#.to_vec()),
            "/studio.css" => (
                "text/css; charset=utf-8",
                include_bytes!("studio.css").to_vec(),
            ),
            _ => return Err("unknown resource".into()),
        });
    }
    if method != "POST" || !control {
        return Err("missing studio header".into());
    }
    let data: Value = serde_json::from_slice(&raw)?;
    let mut studio = app.lock().map_err(|_| "studio offline")?;
    if path == "/frame" {
        if data["rev"] != studio.rev {
            return Err("stale frame".into());
        }
        let gpu = match data.get("gpu") {
            Some(Value::Bool(false)) => None,
            Some(Value::Bool(true)) => Some(studio.gpu.as_ref().ok_or("CUDA camera not enabled")?),
            None => studio.gpu.as_ref(),
            _ => return Err("invalid gpu flag".into()),
        };
        let (w, h, img) = studio.view.render(&data, None, gpu)?;
        let mut bytes = Vec::with_capacity(img.rgb.len() + 8);
        bytes.extend((w as u32).to_le_bytes());
        bytes.extend((h as u32).to_le_bytes());
        bytes.extend(img.rgb);
        return Ok(("application/octet-stream", bytes));
    }
    Ok((
        "application/json",
        serde_json::to_vec(&studio.action(path, &data)?)?,
    ))
}
fn handle(mut socket: TcpStream, host: &str, app: &Mutex<Studio>) -> R<()> {
    socket.set_read_timeout(Some(Duration::from_secs(5)))?;
    socket.set_write_timeout(Some(Duration::from_secs(10)))?;
    let (status, mime, body) = match request(&socket, host, app) {
        Ok((mime, data)) => ("200 OK", mime, data),
        Err(e) => (
            "400 Bad Request",
            "text/plain; charset=utf-8",
            e.to_string().into_bytes(),
        ),
    };
    write!(socket,"HTTP/1.1 {status}\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nContent-Security-Policy: default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'\r\n\r\n",body.len())?;
    socket.write_all(&body)?;
    Ok(())
}
pub(super) fn serve(port: u16, open: bool, app: Studio) -> R<()> {
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    let addr = listener.local_addr()?;
    println!("http://{addr}/");
    std::io::stdout().flush()?;
    if open {
        let opener = if cfg!(windows) {
            std::path::PathBuf::from(
                std::env::var_os("SystemRoot").unwrap_or_else(|| "C:\\Windows".into()),
            )
            .join("explorer.exe")
        } else if cfg!(target_os = "macos") {
            "open".into()
        } else {
            "xdg-open".into()
        };
        if let Err(error) = std::process::Command::new(opener)
            .arg(format!("http://{addr}/"))
            .spawn()
            .map(|mut child| std::thread::spawn(move || child.wait()))
        {
            eprintln!("Browser launch failed: {error}. Open the address above.");
        }
    }
    let state = Arc::new(Mutex::new(app));
    let active = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        if active.load(Ordering::Relaxed) >= 12 {
            continue;
        }
        let state = state.clone();
        let active = active.clone();
        active.fetch_add(1, Ordering::Relaxed);
        std::thread::spawn(move || {
            let _ = handle(stream, &addr.to_string(), &state);
            active.fetch_sub(1, Ordering::Relaxed);
        });
    }
    Ok(())
}
