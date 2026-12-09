//! # Common Network Utilities

/// Network download utilities.
pub mod downloader {
    use std::time::{Duration, SystemTime};

    use indicatif::{ProgressBar, ProgressState, ProgressStyle};
    use reqwest::header::{
        AUTHORIZATION, CONTENT_RANGE, ETAG, HeaderValue, IF_RANGE, RANGE, RETRY_AFTER,
    };
    use reqwest::{Client, Request, RequestBuilder, Response, StatusCode, Url};

    const MAX_RETRIES: u32 = 5;
    const MAX_RETRY_DELAY_SECS: u64 = 30;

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

    fn retry_delay(value: &HeaderValue, now: SystemTime) -> Option<Duration> {
        let value = value.to_str().ok()?.trim();
        if value.is_empty() {
            return None;
        }
        if value.bytes().all(|byte| byte.is_ascii_digit()) {
            return Some(Duration::from_secs(value.parse().unwrap_or(u64::MAX)));
        }
        let deadline = httpdate::parse_http_date(value).ok()?;
        Some(deadline.duration_since(now).unwrap_or_default())
    }

    enum ResponseBody {
        Full(u64),
        Partial(u64),
    }

    #[derive(Debug, thiserror::Error)]
    enum AttemptError {
        #[error("{0}")]
        Send(reqwest::Error),
        #[error("unexpected HTTP status {status}")]
        Status {
            status: StatusCode,
            retry_after: Option<Duration>,
        },
        #[error("full response missing a content length")]
        MissingLength,
        #[error("invalid partial response")]
        InvalidPartial,
        #[error("response exceeded its declared byte range")]
        OverlongBody,
        #[error("response ended before its declared length")]
        ShortBody,
        #[error("{0}")]
        Read(reqwest::Error),
    }

    impl AttemptError {
        fn from_status(response: &Response) -> Self {
            let status = response.status();
            let retry_after = (status == StatusCode::TOO_MANY_REQUESTS
                || status == StatusCode::SERVICE_UNAVAILABLE)
                .then(|| retry_delay(response.headers().get(RETRY_AFTER)?, SystemTime::now()))
                .flatten();
            Self::Status {
                status,
                retry_after,
            }
        }

        fn retry_via_original(&self, reserve_restart: bool) -> bool {
            match self {
                Self::Send(error) => reserve_restart || error.is_connect() || error.is_redirect(),
                Self::Status { status, .. } => reserve_restart || rejects_range(*status),
                Self::InvalidPartial | Self::MissingLength => true,
                Self::OverlongBody | Self::ShortBody | Self::Read(_) => false,
            }
        }

        fn requires_full_response(&self) -> bool {
            match self {
                Self::Status { status, .. } => rejects_range(*status),
                Self::InvalidPartial | Self::MissingLength | Self::OverlongBody => true,
                Self::Send(_) | Self::ShortBody | Self::Read(_) => false,
            }
        }

        async fn wait_to_retry(&self) {
            let Self::Status {
                status,
                retry_after: Some(delay),
            } = self
            else {
                return;
            };
            assert!(
                *delay <= Duration::from_secs(MAX_RETRY_DELAY_SECS),
                "download failed: HTTP status {status} requested a retry delay longer than {MAX_RETRY_DELAY_SECS} seconds"
            );
            tokio::time::sleep(*delay).await;
        }
    }

    fn rejects_range(status: StatusCode) -> bool {
        status.is_redirection()
            || (status.is_client_error()
                && !matches!(
                    status,
                    StatusCode::REQUEST_TIMEOUT | StatusCode::TOO_MANY_REQUESTS
                ))
    }

    struct Downloader<'a> {
        client: Client,
        original: Request,
        message: &'a str,
        bytes: Vec<u8>,
        total_bytes: u64,
        progress: Option<ProgressBar>,
        validator: Option<(Url, HeaderValue)>,
        resume_via_original: bool,
        retries: u32,
    }

    impl<'a> Downloader<'a> {
        fn new(url: &str, message: &'a str) -> Self {
            let url = Url::parse(url).expect("invalid download URL");
            let client = Client::new();
            // Reqwest extracts Basic Auth from the input URL when it builds the request.
            let original = client
                .get(url)
                .build()
                .unwrap_or_else(|err| panic!("invalid download request: {}", err.without_url()));
            Self {
                client,
                original,
                message,
                bytes: Vec::new(),
                total_bytes: 0,
                progress: None,
                validator: None,
                resume_via_original: false,
                retries: 0,
            }
        }

        async fn download(mut self) -> Vec<u8> {
            loop {
                let target = self.cached_url();
                let used_cached_url = target.is_some();
                let request = self.request(target.unwrap_or(self.original.url()));
                match self.attempt(request).await {
                    Ok(true) => return self.finish(),
                    Ok(false) => continue,
                    Err(error) => self.retry(error, used_cached_url).await,
                }
            }
        }

        fn offset(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn resume(&self) -> Option<&(Url, HeaderValue)> {
            self.validator
                .as_ref()
                .filter(|_| (1..self.total_bytes).contains(&self.offset()))
        }

        fn cached_url(&self) -> Option<&Url> {
            let (url, _) = self.resume()?;
            (!self.resume_via_original && url != self.original.url()).then_some(url)
        }

        fn request(&self, url: &Url) -> RequestBuilder {
            let mut request = self.client.get(url.clone());
            let original_auth = self
                .original
                .headers()
                .get(AUTHORIZATION)
                .filter(|_| url.origin() == self.original.url().origin());
            if let Some(auth) = original_auth {
                request = request.header(AUTHORIZATION, auth);
            }
            let Some((_, etag)) = self.resume() else {
                return request;
            };
            request
                .header(RANGE, format!("bytes={}-", self.offset()))
                .header(IF_RANGE, etag)
        }

        async fn attempt(&mut self, request: RequestBuilder) -> Result<bool, AttemptError> {
            let mut response = request
                .send()
                .await
                .map_err(|err| AttemptError::Send(err.without_url()))?;
            let body_end_bytes = match self.response_body(&response)? {
                ResponseBody::Full(length_bytes) => self.start_body(&response, length_bytes),
                ResponseBody::Partial(end_bytes) => end_bytes,
            };
            self.read_body(&mut response, body_end_bytes).await
        }

        fn response_body(&self, response: &Response) -> Result<ResponseBody, AttemptError> {
            let status = response.status();
            if status == StatusCode::OK || status == StatusCode::NON_AUTHORITATIVE_INFORMATION {
                return response
                    .content_length()
                    .map(ResponseBody::Full)
                    .ok_or(AttemptError::MissingLength);
            }
            if status == StatusCode::PARTIAL_CONTENT {
                return self
                    .partial_end(response)
                    .map(ResponseBody::Partial)
                    .ok_or(AttemptError::InvalidPartial);
            }
            Err(AttemptError::from_status(response))
        }

        fn partial_end(&self, response: &Response) -> Option<u64> {
            let (url, etag) = self.resume()?;
            // A conforming If-Range response can omit the ETag.
            if response.url() != url || response.headers().get(ETAG).is_some_and(|v| v != etag) {
                return None;
            }
            range_end(response, self.offset(), self.total_bytes)
        }

        fn start_body(&mut self, response: &Response, length_bytes: u64) -> u64 {
            self.bytes.clear();
            self.bytes.reserve(length_bytes as usize);
            self.total_bytes = length_bytes;
            self.validator = strong_etag(response).map(|etag| (response.url().clone(), etag));
            self.resume_via_original = false;

            if let Some(bar) = self.progress.take() {
                bar.finish_and_clear();
            }
            self.progress = Some(download_progress(length_bytes, self.message));
            length_bytes
        }

        async fn read_body(
            &mut self,
            response: &mut Response,
            body_end_bytes: u64,
        ) -> Result<bool, AttemptError> {
            while let Some(chunk) = response
                .chunk()
                .await
                .map_err(|err| AttemptError::Read(err.without_url()))?
            {
                if chunk.len() as u64 > body_end_bytes - self.offset() {
                    return Err(AttemptError::OverlongBody);
                }
                self.bytes.extend_from_slice(&chunk);
                if let Some(bar) = self.progress.as_ref() {
                    bar.set_position(self.offset());
                }
            }

            if self.offset() < body_end_bytes {
                return Err(AttemptError::ShortBody);
            }
            Ok(self.offset() == self.total_bytes)
        }

        async fn retry(&mut self, error: AttemptError, used_cached_url: bool) {
            assert!(
                self.retries < MAX_RETRIES,
                "download failed after {MAX_RETRIES} retries: {error}"
            );
            self.retries += 1;
            self.choose_retry_route(&error, used_cached_url);
            error.wait_to_retry().await;
        }

        fn choose_retry_route(&mut self, error: &AttemptError, used_cached_url: bool) {
            // Leave one more retry for a full GET if the original URL resolves to a
            // different serving URL and the returned range cannot be used.
            let reserve_restart = self.retries >= MAX_RETRIES - 1;
            if used_cached_url && error.retry_via_original(reserve_restart) {
                self.resume_via_original = true;
                return;
            }
            if error.requires_full_response() {
                self.validator = None;
            }
        }

        fn finish(self) -> Vec<u8> {
            if let Some(bar) = self.progress {
                bar.finish_with_message(self.message.to_owned());
            }
            self.bytes
        }
    }

    fn download_progress(total_bytes: u64, message: &str) -> ProgressBar {
        let bar = ProgressBar::new(total_bytes);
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
        bar.set_message(message.to_owned());
        bar
    }

    /// Download the file at `url` and display `message` on its progress bar.
    ///
    /// # Assumptions
    ///
    /// Call this function outside a Tokio runtime, with a valid HTTP or HTTPS URL.
    /// A full response must have a known body length.
    ///
    /// # Guarantees
    ///
    /// Returns the complete file as bytes. The downloader retries up to five times.
    /// With a strong ETag it requests the remaining bytes from the serving URL.
    /// If a direct resume is rejected or the serving URL fails repeatedly, it retries
    /// through the original URL. It appends a partial response only when the serving URL,
    /// byte range, and validator agree with the buffered prefix.
    ///
    /// # Panics
    ///
    /// Panics if the runtime or URL assumptions are violated, if the download fails after
    /// five retries, or if a rate-limited or unavailable server requests a retry delay
    /// longer than 30 seconds.
    #[tokio::main(flavor = "current_thread")]
    pub async fn download_file_as_bytes(url: &str, message: &str) -> Vec<u8> {
        Downloader::new(url, message).download().await
    }

    #[cfg(test)]
    mod tests;

    #[cfg(test)]
    mod retry_delay_tests {
        use super::retry_delay;
        use reqwest::header::HeaderValue;
        use std::time::{Duration, UNIX_EPOCH};

        #[test]
        fn reads_an_http_date_in_retry_after() {
            let header = HeaderValue::from_static("Thu, 01 Jan 1970 00:00:10 GMT");
            assert_eq!(
                retry_delay(&header, UNIX_EPOCH),
                Some(Duration::from_secs(10))
            );
        }
    }
}
