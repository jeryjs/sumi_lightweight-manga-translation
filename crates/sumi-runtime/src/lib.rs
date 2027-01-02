//! Sumi runtime: ONNX Runtime setup + session factory, hardware probe, HTTP agent and the model
//! downloader. Takes explicit settings; never reads an application config file.

pub mod bind;
pub mod hardware;
pub mod http;
pub mod models;
pub mod ortfetch;
pub mod runtime;
