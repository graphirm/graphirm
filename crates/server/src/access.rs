//! Who may reach the server: start-up checks for the key and the origins, and the policy sent with the web app.

use axum::http::HeaderValue;
use axum::http::Uri;
use axum::http::header::CONTENT_SECURITY_POLICY;
use axum::response::Response;

use crate::error::ServerError;

/// Sent with every page and file of the web app. Scripts, styles and connections only from this server; images only
/// from this server or inside the text; no embedding in another site.
const WEB_APP_POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; \
     font-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// Refuse an empty or blank API key, which would leave every route open.
pub fn check_api_key(key: &str) -> Result<(), ServerError> {
    if key.trim().is_empty() {
        return Err(ServerError::Config(
            "GRAPHIRM_API_KEY is not set or is empty. \
             Set it to a strong secret to protect the API. \
             Example: GRAPHIRM_API_KEY=$(openssl rand -hex 32) ./graphirm serve"
                .to_string(),
        ));
    }
    Ok(())
}

/// Parse a comma-separated list of origins. An entry that no browser would ever send is an error, so that a typo is
/// noticed at start.
pub fn parse_allowed_origins(raw: &str) -> Result<Vec<String>, ServerError> {
    raw.split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(|entry| check_origin(entry).map(|()| entry.to_string()))
        .collect()
}

/// An origin is `http://host` or `https://host`, with an optional port and nothing after it.
pub(crate) fn check_origin(entry: &str) -> Result<(), ServerError> {
    let usable = entry.parse::<Uri>().is_ok_and(|uri| {
        matches!(uri.scheme_str(), Some("http" | "https"))
            && uri
                .authority()
                .is_some_and(|authority| entry.ends_with(&format!("://{authority}")))
            && !entry.contains(['*', '@'])
    });
    if usable {
        return Ok(());
    }
    Err(ServerError::Config(format!(
        "GRAPHIRM_ALLOWED_ORIGINS: '{entry}' is not an origin. \
         Use entries like https://app.example.com or http://localhost:5173, without a path and without '*'"
    )))
}

/// Add the web app's Content-Security-Policy to a response.
pub(crate) async fn add_web_app_policy(mut response: Response) -> Response {
    response.headers_mut().insert(
        CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(WEB_APP_POLICY),
    );
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_blank_keys_are_refused() {
        for key in ["", " ", "\t\n"] {
            let message = check_api_key(key).unwrap_err().to_string();
            assert!(message.contains("GRAPHIRM_API_KEY"), "{message}");
        }
        assert!(check_api_key("a-key").is_ok());
    }

    #[test]
    fn origins_are_split_and_trimmed() {
        assert!(parse_allowed_origins("").unwrap().is_empty());
        assert_eq!(
            parse_allowed_origins(" https://app.example.com, http://localhost:5173 ,").unwrap(),
            ["https://app.example.com", "http://localhost:5173"]
        );
        assert!(parse_allowed_origins("http://127.0.0.1:3000,http://[::1]:3000").is_ok());
    }

    #[test]
    fn entries_that_are_not_origins_are_refused() {
        for entry in [
            "*",
            "null",
            "app.example.com",
            "https://app.example.com/",
            "https://app.example.com/path",
            "https://*.example.com",
            "https://user@example.com",
            "ftp://example.com",
            "bad\norigin",
        ] {
            let list = format!("https://app.example.com,{entry}");
            let message = parse_allowed_origins(&list).unwrap_err().to_string();
            assert!(
                message.contains("GRAPHIRM_ALLOWED_ORIGINS"),
                "{entry}: {message}"
            );
        }
    }
}
