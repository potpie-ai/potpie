//! The address on this machine to which a browser returns after a sign-in
//! (ACC-3 in `interfaces.md`).

use std::convert::Infallible;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use http_body_util::{BodyExt, Full, Limited};
use hyper::body::{Bytes, Incoming};
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use tokio::net::TcpListener;
use tokio::sync::mpsc;

/// More than any provider sends.
const MAX_BODY: usize = 64 * 1024;

/// What a browser sent.
pub struct Visit {
    pub method: Method,
    pub path: String,
    pub query: String,
    /// The value of `X-Potpie-Cli-State`.
    pub state: Option<String>,
    pub body: Bytes,
}

/// What a browser gets back.
pub struct Reply {
    pub status: StatusCode,
    pub content_type: &'static str,
    pub body: String,
}

impl Reply {
    pub fn new(status: StatusCode, content_type: &'static str, body: impl Into<String>) -> Self {
        Self {
            status,
            content_type,
            body: body.into(),
        }
    }
}

/// A listener on the first free port of `ports`.
pub async fn listen(
    host: &str,
    ports: impl IntoIterator<Item = u16>,
) -> Result<(TcpListener, u16), String> {
    let mut last = "no port to try".to_owned();
    for port in ports {
        match TcpListener::bind((host, port)).await {
            Ok(listener) => {
                let port = listener.local_addr().map_or(port, |address| address.port());
                return Ok((listener, port));
            }
            Err(error) => last = format!("port {port}: {error}"),
        }
    }
    Err(format!("no free port on {host} ({last})"))
}

/// Answers visits until `answer` accepts one, or nothing after `limit`. The
/// page with `origin` may call it from its scripts.
pub async fn wait<T: Send + 'static>(
    listener: TcpListener,
    origin: Option<String>,
    limit: Duration,
    answer: impl Fn(Visit) -> (Reply, Option<T>) + Send + Sync + 'static,
) -> Option<T> {
    let (sender, mut receiver) = mpsc::channel(1);
    let answer = Arc::new(answer);
    let serve = async {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            };
            let (answer, sender) = (answer.clone(), sender.clone());
            let origin = origin.clone();
            // A browser can open a connection that it never uses.
            tokio::spawn(async move {
                let (found, mut taken) = mpsc::channel(1);
                let service = hyper::service::service_fn(move |request| {
                    let (answer, found, origin) = (answer.clone(), found.clone(), origin.clone());
                    async move {
                        let visit = read(request).await;
                        let (reply, value) = answer(visit);
                        if let Some(value) = value {
                            let _ = found.try_send(value);
                        }
                        Ok::<_, Infallible>(respond(reply, origin.as_deref()))
                    }
                });
                let connection = hyper::server::conn::http1::Builder::new()
                    .keep_alive(false)
                    .serve_connection(TokioIo::new(stream), service);
                let _ = connection.await;
                // The browser has its answer now, so the process may end.
                if let Ok(value) = taken.try_recv() {
                    let _ = sender.send(value).await;
                }
            });
        }
    };
    let ended: std::pin::Pin<Box<dyn Future<Output = ()> + Send>> = Box::pin(serve);
    tokio::select! {
        () = ended => None,
        value = receiver.recv() => value,
        () = tokio::time::sleep(limit) => None,
    }
}

async fn read(request: Request<Incoming>) -> Visit {
    let state = request.headers().get("x-potpie-cli-state");
    let state = state.and_then(|value| value.to_str().ok());
    let state = state.map(str::to_owned);
    let (method, uri) = (request.method().clone(), request.uri().clone());
    let body = Limited::new(request.into_body(), MAX_BODY).collect().await;
    Visit {
        method,
        path: uri.path().to_owned(),
        query: uri.query().unwrap_or_default().to_owned(),
        state,
        body: body.map(|body| body.to_bytes()).unwrap_or_default(),
    }
}

fn respond(reply: Reply, origin: Option<&str>) -> Response<Full<Bytes>> {
    let mut response = Response::builder()
        .status(reply.status)
        .header("content-type", reply.content_type)
        .header("cache-control", "no-store");
    if let Some(origin) = origin {
        response = response
            .header("access-control-allow-origin", origin)
            .header("access-control-allow-methods", "POST, OPTIONS")
            .header(
                "access-control-allow-headers",
                "Content-Type, Authorization, X-Potpie-Cli-State",
            )
            .header("access-control-allow-private-network", "true")
            .header("access-control-max-age", "600");
    }
    response
        .body(Full::new(reply.body.into()))
        .unwrap_or_default()
}
