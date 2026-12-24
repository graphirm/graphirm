//! The policy sent with the web app.

use axum::http::HeaderValue;
use axum::http::header::CONTENT_SECURITY_POLICY;
use axum::response::Response;

/// Sent with every page and file of the web app. Scripts, styles and connections only from this server; images only
/// from this server or inside the text; no embedding in another site.
const WEB_APP_POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; \
     font-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// Add the web app's Content-Security-Policy to a response.
pub(crate) async fn add_web_app_policy(mut response: Response) -> Response {
    response.headers_mut().insert(
        CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(WEB_APP_POLICY),
    );
    response
}
