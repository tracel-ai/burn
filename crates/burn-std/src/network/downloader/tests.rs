use super::download_file_as_bytes;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant};

fn listen() -> TcpListener {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    listener
}

fn accept_within(listener: &TcpListener) -> TcpStream {
    let timeout = Duration::from_secs(5);
    let start = Instant::now();
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_read_timeout(Some(timeout)).unwrap();
                return stream;
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                if start.elapsed() > timeout {
                    panic!("timed out waiting for a download connection");
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(err) => panic!("accept failed: {err}"),
        }
    }
}

fn read_headers(stream: &TcpStream) -> String {
    let mut reader = BufReader::new(stream);
    let mut headers = String::new();
    loop {
        let start = headers.len();
        assert_ne!(
            reader.read_line(&mut headers).unwrap(),
            0,
            "connection closed before the request headers ended"
        );
        if &headers[start..] == "\r\n" {
            return headers;
        }
    }
}

fn respond(listener: &TcpListener, response: &str) -> String {
    respond_on(accept_within(listener), response)
}

fn respond_on(mut stream: TcpStream, response: &str) -> String {
    let headers = read_headers(&stream);
    stream.write_all(response.as_bytes()).unwrap();
    headers
}

fn request_header<'a>(request: &'a str, name: &str) -> Option<&'a str> {
    request
        .lines()
        .skip(1)
        .filter_map(|line| line.split_once(':'))
        .find_map(|(key, value)| key.eq_ignore_ascii_case(name).then(|| value.trim()))
}

const INTERRUPTED: &str =
    "HTTP/1.1 200 OK\r\nContent-Length: 11\r\nETag: \"v1\"\r\nConnection: close\r\n\r\nhello";
const REMAINDER: &str = "HTTP/1.1 206 Partial Content\r\nContent-Length: 6\r\nContent-Range: bytes 5-10/11\r\nConnection: close\r\n\r\n world";
const REPLACEMENT: &str =
    "HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\ngoodbye all";
const FORBIDDEN: &str = "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
const UNAVAILABLE: &str =
    "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
const SIGNED_ASSET: &str = "/asset?signature=FirstAb";

fn redirect(location: &str) -> String {
    format!(
        "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    )
}

fn partial_response(start: usize, end: usize, body: &str) -> String {
    let length = end - start + 1;
    format!(
        "HTTP/1.1 206 Partial Content\r\nContent-Length: {length}\r\nContent-Range: bytes {start}-{end}/11\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n{body}"
    )
}

fn download<'a>(
    responses: impl IntoIterator<Item = &'a str> + Send,
    expected: &[u8],
) -> Vec<String> {
    let listener = listen();
    let url = format!("http://{}/model.bin", listener.local_addr().unwrap());
    download_from(listener, &url, responses, expected)
}

fn download_from<'a>(
    listener: TcpListener,
    url: &str,
    responses: impl IntoIterator<Item = &'a str> + Send,
    expected: &[u8],
) -> Vec<String> {
    thread::scope(|scope| {
        let server = scope.spawn(move || {
            responses
                .into_iter()
                .map(|response| respond(&listener, response))
                .collect()
        });

        assert_eq!(download_file_as_bytes(url, "model"), expected);
        server.join().unwrap()
    })
}

fn assert_resume(headers: &str, offset: usize) {
    assert_eq!(
        request_header(headers, "range"),
        Some(format!("bytes={offset}-").as_str())
    );
    assert_eq!(request_header(headers, "if-range"), Some("\"v1\""));
}

#[test]
fn resumes_after_five_drops_and_continues_after_a_short_range() {
    let partials = [
        partial_response(5, 10, " "),
        partial_response(6, 10, "w"),
        partial_response(7, 10, "o"),
        partial_response(8, 10, "r"),
        // A valid short range still needs a follow-up after all five retries were used.
        partial_response(9, 9, "l"),
        partial_response(10, 10, "d"),
    ];
    let requests = download(
        std::iter::once(INTERRUPTED).chain(partials.iter().map(String::as_str)),
        b"hello world",
    );
    for (offset, headers) in (5..).zip(&requests[1..]) {
        assert_resume(headers, offset);
    }
}

#[test]
fn keeps_basic_auth_on_resume_from_the_same_origin() {
    let listener = listen();
    let url = format!(
        "http://reader:fixture@{}/model.bin",
        listener.local_addr().unwrap()
    );
    let requests = download_from(listener, &url, [INTERRUPTED, REMAINDER], b"hello world");
    assert_resume(&requests[1], 5);
    assert_eq!(
        request_header(&requests[1], "authorization"),
        Some("Basic cmVhZGVyOmZpeHR1cmU=")
    );
}

#[test]
fn keeps_basic_auth_on_the_original_origin() {
    let original = listen();
    let asset = listen();
    let url = format!(
        "http://reader:fixture@{}/model.bin",
        original.local_addr().unwrap()
    );
    let redirect = redirect(&format!("http://{}/asset.bin", asset.local_addr().unwrap()));

    thread::scope(|scope| {
        scope.spawn(move || {
            let initial = respond(&original, &redirect);
            let redirected = respond(&asset, INTERRUPTED);
            let resumed = respond(&asset, REMAINDER);
            assert!(request_header(&initial, "authorization").is_some());
            assert!(request_header(&redirected, "authorization").is_none());
            assert!(request_header(&resumed, "authorization").is_none());
        });

        assert_eq!(download_file_as_bytes(&url, "model"), b"hello world");
    });
}

#[test]
fn retries_via_the_original_url_after_a_redirect_target_expires() {
    let initial = redirect(SIGNED_ASSET);
    let refreshed = redirect("/asset?signature=second");
    let requests = download(
        [&initial, INTERRUPTED, FORBIDDEN, &refreshed, REPLACEMENT],
        b"goodbye all",
    );
    assert!(requests[2].starts_with(&format!("GET {SIGNED_ASSET} ")));
    assert!(requests[3].starts_with("GET /model.bin "));
    assert_resume(&requests[3], 5);
    assert!(requests[4].starts_with("GET /asset?signature=second "));
}

#[test]
fn retries_via_the_original_url_if_the_redirect_target_is_unreachable() {
    let original = listen();
    let asset = listen();
    let url = format!("http://{}/model.bin", original.local_addr().unwrap());
    let redirect = redirect(&format!("http://{}/asset.bin", asset.local_addr().unwrap()));

    thread::scope(|scope| {
        scope.spawn(move || {
            respond(&original, &redirect);
            let stream = accept_within(&asset);
            drop(asset);
            respond_on(stream, INTERRUPTED);

            let restarted = respond(&original, REPLACEMENT);
            assert_resume(&restarted, 5);
        });

        assert_eq!(download_file_as_bytes(&url, "model"), b"goodbye all");
    });
}

#[test]
fn resumes_through_the_redirect_when_the_asset_requires_a_referer() {
    let listener = listen();
    let url = format!("http://{}/model.bin", listener.local_addr().unwrap());
    let location = redirect(SIGNED_ASSET);
    let short = partial_response(5, 5, " ");
    let tail = partial_response(6, 10, "world");
    let requests = download_from(
        listener,
        &url,
        [
            &location,
            INTERRUPTED,
            FORBIDDEN,
            &location,
            &short,
            &location,
            &tail,
        ],
        b"hello world",
    );

    assert_eq!(request_header(&requests[1], "referer"), Some(url.as_str()));
    assert!(request_header(&requests[2], "referer").is_none());
    for (request, offset) in [(3, 5), (5, 6)] {
        assert!(requests[request].starts_with("GET /model.bin "));
        assert_resume(&requests[request], offset);
        let redirected = &requests[request + 1];
        assert_eq!(request_header(redirected, "referer"), Some(url.as_str()));
        assert_resume(redirected, offset);
    }
}

#[test]
fn leaves_a_full_retry_after_a_persistently_unavailable_target() {
    let initial = redirect(SIGNED_ASSET);
    let refreshed = redirect("/asset?signature=second");
    let different_body = partial_response(5, 10, "ye all");
    let requests = download(
        [
            &initial,
            INTERRUPTED,
            UNAVAILABLE,
            UNAVAILABLE,
            UNAVAILABLE,
            &refreshed,
            &different_body,
            &refreshed,
            REPLACEMENT,
        ],
        b"goodbye all",
    );

    assert!(requests[5].starts_with("GET /model.bin "));
    assert_resume(&requests[5], 5);
    assert!(requests[6].starts_with("GET /asset?signature=second "));
    assert!(requests[7].starts_with("GET /model.bin "));
    assert!(request_header(&requests[7], "range").is_none());
}

#[test]
fn retries_via_the_original_url_when_the_target_closes_before_headers() {
    let initial = redirect(SIGNED_ASSET);
    let requests = download(
        [&initial, INTERRUPTED, "", "", "", REPLACEMENT],
        b"goodbye all",
    );

    assert!(requests[5].starts_with("GET /model.bin "));
    assert_resume(&requests[5], 5);
}

#[test]
fn restarts_when_the_original_url_rejects_a_range() {
    let requests = download([INTERRUPTED, FORBIDDEN, REPLACEMENT], b"goodbye all");
    assert_resume(&requests[1], 5);
    assert!(request_header(&requests[2], "range").is_none());
}

#[test]
fn accepts_a_full_non_authoritative_response() {
    let full = REPLACEMENT.replacen("200 OK", "203 Non-Authoritative Information", 1);
    download([full.as_str()], b"goodbye all");
}

#[test]
fn retries_transient_errors_at_the_same_signed_url() {
    let listener = listen();
    let url = format!("http://{}/model.bin", listener.local_addr().unwrap());
    thread::scope(|scope| {
        scope.spawn(move || {
            respond(&listener, &redirect(SIGNED_ASSET));
            respond(&listener, INTERRUPTED);
            let error = respond(
                &listener,
                "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 6\r\nConnection: close\r\n\r\nFAILED",
            );
            let mut stream = accept_within(&listener);
            let limited = read_headers(&stream);
            let sent_at = Instant::now();
            stream
                .write_all(b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .unwrap();
            drop(stream);

            let resumed = respond(&listener, REMAINDER);
            assert!(sent_at.elapsed() >= Duration::from_secs(1));
            let target = format!("GET {SIGNED_ASSET} ");
            for request in [error, limited, resumed] {
                assert!(request.starts_with(&target));
                assert_resume(&request, 5);
            }
        });

        assert_eq!(download_file_as_bytes(&url, "model"), b"hello world");
    });
}

#[test]
#[should_panic(expected = "requested a retry delay longer than 30 seconds")]
fn rejects_a_retry_after_delay_over_the_limit() {
    let unavailable = "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 31\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    download([unavailable], b"");
}

#[test]
fn replaces_partial_body_when_range_is_ignored() {
    let requests = download([INTERRUPTED, REPLACEMENT], b"goodbye all");
    assert_resume(&requests[1], 5);
}

#[test]
fn rejects_partial_response_at_wrong_offset() {
    let wrong_offset = partial_response(6, 10, "world");
    let requests = download([INTERRUPTED, &wrong_offset, REPLACEMENT], b"goodbye all");
    assert!(request_header(&requests[2], "range").is_none());
}

#[test]
fn rejects_partial_response_with_changed_etag() {
    let changed = partial_response(5, 10, "ye all").replace("\"v1\"", "\"v2\"");
    let requests = download([INTERRUPTED, &changed, REPLACEMENT], b"goodbye all");
    assert_resume(&requests[1], 5);
    assert!(request_header(&requests[2], "range").is_none());
}

#[test]
fn restarts_after_disconnect_without_a_strong_etag() {
    let weak_etag = INTERRUPTED.replace("ETag: \"v1\"", "ETag: W/\"v1\"");
    let requests = download([weak_etag.as_str(), REPLACEMENT], b"goodbye all");
    assert!(request_header(&requests[1], "range").is_none());
}
