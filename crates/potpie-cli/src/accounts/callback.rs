//! The address on this machine to which a browser returns after a sign-in
//! (ACC-3 in `interfaces.md`).

use std::convert::Infallible;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use http_body_util::Full;
use hyper::body::{Bytes, Incoming};
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use tokio::net::TcpListener;
use tokio::sync::mpsc;

/// What a browser sent.
pub struct Visit {
    pub path: String,
    pub query: String,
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

/// Answers visits until `answer` accepts one, or nothing after `limit`.
pub async fn wait<T: Send + 'static>(
    listener: TcpListener,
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
            // A browser can open a connection that it never uses.
            tokio::spawn(async move {
                let (found, mut taken) = mpsc::channel(1);
                let service = hyper::service::service_fn(move |request| {
                    let (answer, found) = (answer.clone(), found.clone());
                    async move {
                        let visit = read(&request);
                        let (reply, value) = answer(visit);
                        if let Some(value) = value {
                            let _ = found.try_send(value);
                        }
                        Ok::<_, Infallible>(respond(reply))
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

fn read(request: &Request<Incoming>) -> Visit {
    let uri = request.uri();
    Visit {
        path: uri.path().to_owned(),
        query: uri.query().unwrap_or_default().to_owned(),
    }
}

fn respond(reply: Reply) -> Response<Full<Bytes>> {
    Response::builder()
        .status(reply.status)
        .header("content-type", reply.content_type)
        .header("cache-control", "no-store")
        .body(Full::new(reply.body.into()))
        .unwrap_or_default()
}
