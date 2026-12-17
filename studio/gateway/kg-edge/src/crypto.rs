use base64::Engine;
use ring::{digest, hmac};

/// Constant-time comparison matching `hmac.compare_digest` for strings/bytes.
pub fn const_time_eq(a: &[u8], b: &[u8]) -> bool {
    let k = hmac::Key::new(hmac::HMAC_SHA256, b"kg-edge-ct-eq");
    let tag = hmac::sign(&k, a);
    a.len() == b.len() && hmac::verify(&k, b, tag.as_ref()).is_ok()
}

/// Lowercase SHA-256 hex digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    let d = digest::digest(&digest::SHA256, data);
    hex_lower(d.as_ref())
}

/// Lowercase HMAC-SHA256 hex digest of `msg` with `key`.
pub fn hmac_sha256_hex(key: &[u8], msg: &[u8]) -> String {
    let k = hmac::Key::new(hmac::HMAC_SHA256, key);
    let tag = hmac::sign(&k, msg);
    hex_lower(tag.as_ref())
}

pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// The username and password of an HTTP Basic `Authorization` header, read as `proxy.py:_decide_basic` reads them, or
/// None for any other header or one that does not decode.
pub fn basic_credentials(hdr: &str) -> Option<(String, String)> {
    let b64 = hdr.strip_prefix("Basic ")?;
    let decoded = base64::engine::general_purpose::STANDARD.decode(b64).ok()?;
    let text = String::from_utf8(decoded).ok()?;
    let (u, p) = text.split_once(':')?;
    Some((u.to_string(), p.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_empty() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn test_basic_auth() {
        let tok = base64::engine::general_purpose::STANDARD.encode(b"alice:correct horse");
        let hdr = format!("Basic {tok}");
        assert_eq!(basic_credentials(&hdr), Some(("alice".to_string(), "correct horse".to_string())));
        assert_eq!(basic_credentials("Bearer xyz"), None);
        assert_eq!(basic_credentials("Basic !!!"), None);
        let no_colon = base64::engine::general_purpose::STANDARD.encode(b"alice");
        assert_eq!(basic_credentials(&format!("Basic {no_colon}")), None);
    }

    #[test]
    fn test_hmac() {
        let sig = hmac_sha256_hex(b"secret", b"1700000000\nalice");
        assert_eq!(sig.len(), 64);
    }
}
