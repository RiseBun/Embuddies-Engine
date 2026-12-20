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

// The first line describes byte lengths only. Mesh buffers are borrowed
// from this request and cannot refer to any paths on the host.
fn robot_upload(raw: &[u8]) -> R<Value> {
    let offset = raw
        .iter()
        .take(32768)
        .position(|&x| x == b'\n')
        .ok_or("missing upload manifest")?;
    let header: Value = serde_json::from_slice(&raw[..offset])?;
    let rev = header["rev"].as_u64().ok_or("missing scene revision")?;
    let list = header["files"].as_array().ok_or("missing upload files")?;
    if !(1..=128).contains(&list.len()) {
        return Err("select one URDF or MJCF with up to 127 meshes".into());
    }
    let mut data = &raw[offset + 1..];
    let mut xml = None;
    let mut mjcf = false;
    let mut files = std::collections::HashMap::new();
    for item in list {
        let name = item["name"].as_str().ok_or("missing file name")?;
        if name.is_empty() || name.len() > 255 || name.contains(['/', '\\', ':', '\0']) {
            return Err("invalid file name".into());
        }
        let n = usize::try_from(item["size"].as_u64().ok_or("missing file size")?)?;
        if n == 0 || n > data.len() {
            return Err("truncated or empty file".into());
        }
        let (part, tail) = data.split_at(n);
        data = tail;
        match name
            .rsplit('.')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str()
        {
            "urdf" if xml.is_none() && n <= 1024 * 1024 => xml = Some(std::str::from_utf8(part)?),
            "xml" | "mjcf" if xml.is_none() && n <= 1024 * 1024 => {
                xml = Some(std::str::from_utf8(part)?);
                mjcf = true;
            }
            "obj" | "stl" | "xml" => {
                if files.insert(name.to_owned(), part).is_some() {
                    return Err("duplicate mesh name".into());
                }
            }
            _ => {
                return Err(
                    "select one UTF-8 URDF or MJCF (up to 1 MiB) with optional OBJ/STL files"
                        .into(),
                )
            }
        }
    }
    if !data.is_empty() {
        return Err("unexpected trailing bytes".into());
    }
    let text = xml.ok_or("missing model")?;
    let scene = if mjcf {
        emb_world::mjcf::from_upload(text, &files)?
    } else {
        emb_world::urdf::from_upload(text, &files)?
    };
    let mut doc: Value = serde_json::from_str(&scene)?;
    if scene.len() > 15_900_000 {
        return Err("expanded robot exceeds scene budget".into());
    }
    if !mjcf {
        doc["name"] = doc["urdf"]["name"].clone();
    }
    Ok(serde_json::json!({"rev":rev,"scene":doc}))
}

#[cfg(feature = "research")]
fn index() -> Vec<u8> {
    include_str!("index.html")
        .replace("<!-- extensions -->", include_str!("lab.html"))
        .into_bytes()
}
#[cfg(not(feature = "research"))]
fn index() -> Vec<u8> {
    include_bytes!("index.html").to_vec()
}
fn request(stream: &TcpStream, host: &str, app: &App) -> R<(&'static str, Vec<u8>)> {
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
        let max = match path {
            "/robot" if control && rejected.is_none() => 8 * 1024 * 1024,
            "/load" if control && rejected.is_none() => 16 * 1024 * 1024,
            _ => 1024 * 1024,
        };
        raw.resize(size.filter(|x| *x <= max).ok_or("invalid request size")?, 0);
        r.read_exact(&mut raw)?;
    }
    if let Some(reason) = rejected {
        return Err(reason.into());
    }
    if method == "GET" {
        return Ok(match path {
            "/" if app.legacy.is_none()=>("text/html; charset=utf-8",include_bytes!("core2.html").to_vec()),
            "/core2-view.js"=>("text/javascript; charset=utf-8",include_bytes!("core2-view.js").to_vec()),
            "/core2/config"=>("application/json",serde_json::to_vec(&app.config)?),
            "/" => (
                "text/html; charset=utf-8",
                index(),
            ),
            "/core2"=>("text/html; charset=utf-8",include_bytes!("core2.html").to_vec()),
            "/core2.xml"=>("application/xml",app.xml.as_bytes().to_vec()),
            "/core2.js"=>("text/javascript; charset=utf-8",include_bytes!("core2.js").to_vec()),
            "/core2.css"=>("text/css; charset=utf-8",include_bytes!("core2.css").to_vec()),
            "/studio.js" => (
                "text/javascript; charset=utf-8",
                {
                    #[cfg(feature="research")]
                    let data=concat!(include_str!("studio.js"),"\n",include_str!("lab.js"));
                    #[cfg(not(feature="research"))]
                    let data=include_str!("studio.js");
                    data.as_bytes().to_vec()
                },
            ),
            "/favicon.ico"=>("image/svg+xml",br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><path fill="teal" d="M16 1 30 9V24L16 31 2 24V9Z"/></svg>"#.to_vec()),
            "/studio.css" => (
                "text/css; charset=utf-8",
                {
                    #[cfg(feature="research")]
                    let data=concat!(include_str!("studio.css"),"\n",include_str!("lab.css"));
                    #[cfg(not(feature="research"))]
                    let data=include_str!("studio.css");
                    data.as_bytes().to_vec()
                },
            ),
            _ => return Err("unknown resource".into()),
        });
    }
    if method != "POST" || !control {
        return Err("missing studio header".into());
    }
    let (path, data): (&str, Value) = if path == "/robot" {
        ("/load", robot_upload(&raw)?)
    } else {
        (path, serde_json::from_slice(&raw)?)
    };
    if path == "/core2" {
        return Ok((
            "application/json",
            serde_json::to_vec(&crate::core2::experiment(&data)?)?,
        ));
    }
    let mut studio = app
        .legacy
        .as_ref()
        .ok_or("Core 2 only")?
        .lock()
        .map_err(|_| "studio offline")?;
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
fn handle(mut socket: TcpStream, host: &str, app: &App) -> R<()> {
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
struct App {
    legacy: Option<Mutex<Studio>>,
    xml: String,
    config: Value,
}
pub(super) fn serve(port: u16, open: bool, app: Studio) -> R<()> {
    host(
        port,
        open,
        App {
            legacy: Some(Mutex::new(app)),
            xml: include_str!("../../../../../examples/core2-servo.xml").into(),
            config: serde_json::json!({"legacy":true,"controls":2}),
        },
    )
}
pub(super) fn native(port: u16, open: bool, xml: String, gpu: Option<i32>) -> R<()> {
    let compiled = emb_world::mjcf::compile_core2(&xml)?;
    let controls = compiled["model"]["drives"]
        .as_array()
        .ok_or("missing drives")?
        .len();
    let m = emb_core2::step::Model::new(serde_json::from_value(compiled["model"].clone())?)?;
    m.pack()?;
    host(
        port,
        open,
        App {
            legacy: None,
            xml,
            config: serde_json::json!({"legacy":false,"device":gpu,"controls":controls}),
        },
    )
}
fn host(port: u16, open: bool, app: App) -> R<()> {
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
    let state = Arc::new(app);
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
