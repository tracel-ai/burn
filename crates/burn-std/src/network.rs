//! # Common Network Utilities

/// Network download utilities.
pub mod downloader {
    use indicatif::{ProgressBar, ProgressState, ProgressStyle};
    use reqwest::header::{CONTENT_RANGE, ETAG, HeaderValue, IF_RANGE, RANGE};
    use reqwest::{Client, Response, StatusCode, Url};

    fn strong_etag(response: &Response) -> Option<HeaderValue> {
        let etag = response.headers().get(ETAG)?;
        let opaque = etag.as_bytes().strip_prefix(b"\"")?.strip_suffix(b"\"")?;
        opaque
            .iter()
            .all(|&byte| matches!(byte, 0x21 | 0x23..=0x7e | 0x80..=0xff))
            .then(|| etag.clone())
    }

    // Returns the exclusive end of a valid range for the current download.
    fn range_end(response: &Response, offset: u64, total_size: u64) -> Option<u64> {
        let range = response.headers().get(CONTENT_RANGE)?.to_str().ok()?;
        let (unit, range) = range.split_once(' ')?;
        if !unit.eq_ignore_ascii_case("bytes") {
            return None;
        }
        let (bounds, total) = range.split_once('/')?;
        let (start, end) = bounds.split_once('-')?;
        let parse = |value: &str| -> Option<u64> {
            if !value.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            value.parse().ok()
        };
        let (start, end, total) = (parse(start)?, parse(end)?, parse(total)?);
        if start != offset || start > end || end >= total || total != total_size {
            return None;
        }
        let end = end + 1;
        if response
            .content_length()
            .is_some_and(|len| len != end - start)
        {
            return None;
        }
        Some(end)
    }

    /// Download the file at the specified url.
    /// File download progress is reported with the help of a [progress bar](indicatif).
    ///
    /// # Arguments
    ///
    /// * `url` - The file URL to download.
    /// * `message` - The message to display on the progress bar during download.
    ///
    /// # Returns
    ///
    /// A vector of bytes containing the downloaded file data.
    ///
    /// A connection that drops mid-body is retried. A strong ETag allows the next attempt
    /// to request the remaining bytes with `Range` and `If-Range`. Otherwise the retry
    /// starts a fresh download.
    #[tokio::main(flavor = "current_thread")]
    pub async fn download_file_as_bytes(url: &str, message: &str) -> Vec<u8> {
        const ATTEMPTS: u32 = 5;
        let client = Client::new();
        let msg = message.to_owned();
        let mut bytes: Vec<u8> = Vec::new();
        let mut total_size = 0u64;
        let mut progress: Option<ProgressBar> = None;
        let mut last_error = String::new();
        let mut validator: Option<(Url, HeaderValue)> = None;

        for _attempt in 1..=ATTEMPTS {
            if validator.is_none() || bytes.len() as u64 == total_size {
                bytes.clear();
            }
            let mut request = client.get(url);
            let offset = bytes.len() as u64;
            let resume = validator.as_ref().filter(|_| offset != 0);
            if let Some((_, etag)) = resume {
                request = request
                    .header(RANGE, format!("bytes={offset}-"))
                    .header(IF_RANGE, etag);
            }

            let mut response = match request.send().await {
                Ok(response) => response,
                Err(err) => {
                    last_error = err.to_string();
                    continue;
                }
            };

            let body_end = match response.status() {
                StatusCode::OK => {
                    // A full response replaces any buffered prefix.
                    bytes.clear();
                    validator = None;
                    if let Some(bar) = progress.take() {
                        bar.finish_and_clear();
                    }
                    let Some(length) = response.content_length() else {
                        last_error = "full response missing a content length".into();
                        continue;
                    };
                    total_size = length;
                    validator = strong_etag(&response).map(|etag| (response.url().clone(), etag));
                    total_size
                }
                StatusCode::PARTIAL_CONTENT => {
                    // A conforming If-Range response can omit the ETag.
                    let same_representation = resume.is_some_and(|(url, etag)| {
                        response.url() == url
                            && response
                                .headers()
                                .get(ETAG)
                                .is_none_or(|value| value == etag)
                    });
                    match range_end(&response, offset, total_size) {
                        Some(end) if same_representation => end,
                        _ => {
                            validator = None;
                            last_error = "invalid partial response".into();
                            continue;
                        }
                    }
                }
                status => {
                    if status == StatusCode::RANGE_NOT_SATISFIABLE {
                        validator = None;
                    }
                    last_error = format!("unexpected HTTP status {status}");
                    continue;
                }
            };

            if bytes.is_empty() {
                bytes.reserve(total_size as usize);
                let bar = ProgressBar::new(total_size);
                bar.set_style(
                    ProgressStyle::with_template(
                        "{msg}\n    {wide_bar:.cyan/blue} {bytes}/{total_bytes} ({eta})",
                    )
                    .unwrap()
                    .with_key(
                        "eta",
                        |state: &ProgressState, w: &mut dyn std::fmt::Write| {
                            write!(w, "{:.1}s", state.eta().as_secs_f64()).unwrap()
                        },
                    )
                    .progress_chars("▬  "),
                );
                bar.set_message(msg.clone());
                progress = Some(bar);
            }

            loop {
                match response.chunk().await {
                    Ok(Some(chunk)) => {
                        if chunk.len() as u64 > body_end - bytes.len() as u64 {
                            validator = None;
                            last_error = "response exceeded its declared byte range".into();
                            break;
                        }
                        bytes.extend_from_slice(&chunk);
                        if let Some(bar) = progress.as_ref() {
                            bar.set_position(bytes.len() as u64);
                        }
                    }
                    Ok(None) if bytes.len() as u64 == total_size => {
                        if let Some(bar) = progress.as_ref() {
                            bar.finish_with_message(msg.clone());
                        }
                        return bytes;
                    }
                    Ok(None) => {
                        if (bytes.len() as u64) < body_end {
                            last_error = "response ended before its declared length".into();
                        }
                        break;
                    }
                    Err(err) => {
                        last_error = err.to_string();
                        break;
                    }
                }
            }
        }

        panic!("download of {url} failed after {ATTEMPTS} attempts: {last_error}");
    }

    #[cfg(test)]
    mod tests {
        use super::download_file_as_bytes;
        use std::io::{Read, Write};
        use std::net::{TcpListener, TcpStream};
        use std::thread;
        use std::time::{Duration, Instant};

        fn accept_within(listener: &TcpListener, timeout: Duration) -> TcpStream {
            let start = Instant::now();
            loop {
                match listener.accept() {
                    Ok((stream, _)) => return stream,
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

        fn read_headers(stream: &mut TcpStream) -> String {
            let mut buf = Vec::new();
            let mut byte = [0u8; 1];
            while stream.read(&mut byte).unwrap_or(0) == 1 {
                buf.push(byte[0]);
                if buf.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
            String::from_utf8_lossy(&buf).into_owned()
        }

        const FIRST: &str = "HTTP/1.1 200 OK\r\nContent-Length: 11\r\nETag: \"v1\"\r\nConnection: close\r\n\r\nhello";
        const REMAINDER: &str = "HTTP/1.1 206 Partial Content\r\nContent-Length: 6\r\nContent-Range: bytes 5-10/11\r\nConnection: close\r\n\r\n world";
        const FULL: &str =
            "HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\ngoodbye all";

        fn download(responses: Vec<&'static str>, expected: &[u8]) -> Vec<String> {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let address = listener.local_addr().unwrap();
            let server = thread::spawn(move || {
                let timeout = Duration::from_secs(5);
                responses
                    .into_iter()
                    .map(|response| {
                        let mut stream = accept_within(&listener, timeout);
                        stream.set_read_timeout(Some(timeout)).unwrap();
                        let headers = read_headers(&mut stream).to_ascii_lowercase();
                        stream.write_all(response.as_bytes()).unwrap();
                        headers
                    })
                    .collect()
            });

            let got = download_file_as_bytes(&format!("http://{address}/model.bin"), "model");
            assert_eq!(got, expected);
            server.join().unwrap()
        }

        fn assert_resume(headers: &str) {
            assert!(headers.contains("\r\nrange: bytes=5-\r\n"));
            assert!(headers.contains("\r\nif-range: \"v1\"\r\n"));
        }

        #[test]
        fn resumes_after_dropped_connection() {
            let requests = download(vec![FIRST, REMAINDER], b"hello world");
            assert_resume(&requests[1]);
        }

        #[test]
        fn ignores_http_error_body_when_resuming() {
            let error = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 6\r\nConnection: close\r\n\r\nFAILED";
            let requests = download(vec![FIRST, error, REMAINDER], b"hello world");
            assert_resume(&requests[2]);
        }

        #[test]
        fn replaces_partial_body_when_range_is_ignored() {
            let requests = download(vec![FIRST, FULL], b"goodbye all");
            assert_resume(&requests[1]);
        }

        #[test]
        fn rejects_partial_response_at_wrong_offset() {
            let wrong_offset = "HTTP/1.1 206 Partial Content\r\nContent-Length: 7\r\nContent-Range: bytes 4-10/11\r\nConnection: close\r\n\r\no world";
            let requests = download(vec![FIRST, wrong_offset, FULL], b"goodbye all");
            assert!(!requests[2].contains("\r\nrange:"));
        }

        #[test]
        fn rejects_partial_response_with_changed_etag() {
            let changed = "HTTP/1.1 206 Partial Content\r\nContent-Length: 6\r\nContent-Range: bytes 5-10/11\r\nETag: \"v2\"\r\nConnection: close\r\n\r\nye all";
            let requests = download(vec![FIRST, changed, FULL], b"goodbye all");
            assert_resume(&requests[1]);
            assert!(!requests[2].contains("\r\nrange:"));
        }

        #[test]
        fn restarts_after_disconnect_without_a_strong_etag() {
            let first = "HTTP/1.1 200 OK\r\nContent-Length: 11\r\nETag: W/\"v1\"\r\nConnection: close\r\n\r\nhello";
            let requests = download(vec![first, FULL], b"goodbye all");
            assert!(!requests[1].contains("\r\nrange:"));
        }
    }
}
