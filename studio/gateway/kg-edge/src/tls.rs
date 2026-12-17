use std::path::Path;
use std::sync::Arc;

use rustls::ServerConfig;
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};
use tokio_rustls::TlsAcceptor;

use crate::config::read_secret_file;

pub fn load_tls_acceptor(dir: &Path) -> Result<TlsAcceptor, String> {
    let cert_path = dir.join("cert.pem");
    let key_path = dir.join("key.pem");
    if !cert_path.is_file() || !key_path.is_file() {
        return Err("missing cert.pem/key.pem; run ./setup.sh first".to_string());
    }

    let certs_iter = CertificateDer::pem_file_iter(&cert_path)
        .map_err(|e| format!("could not load cert.pem/key.pem: {e}"))?;
    let mut certs = Vec::new();
    for item in certs_iter {
        let cert = item.map_err(|e| format!("could not load cert.pem/key.pem: {e}"))?;
        certs.push(cert);
    }
    if certs.is_empty() {
        return Err("could not load cert.pem/key.pem: no certificates found".to_string());
    }

    // read as gateway.env is (config.rs read_secret_file): a key others could read, or a link, gets a WARNING
    let key_pem = read_secret_file(&key_path)?;
    let key = PrivateKeyDer::from_pem_slice(&key_pem)
        .map_err(|e| format!("could not load cert.pem/key.pem: {e}"))?;

    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut cfg = ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS12, &rustls::version::TLS13])
        .map_err(|e| format!("could not load cert.pem/key.pem: {e}"))?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|e| format!("could not load cert.pem/key.pem: {e}"))?;

    // HTTP/1.1 only (no h2 ALPN) so browsers/clients negotiate HTTP/1.1 cleanly.
    cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(TlsAcceptor::from(Arc::new(cfg)))
}
