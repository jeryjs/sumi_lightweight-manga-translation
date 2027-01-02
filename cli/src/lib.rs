//! `sumi` CLI library: config, the sumi-engine front-end (`engine`), the model catalog. `sumi serve`
//! runs the sumi-server library (D35). The pipeline itself lives in sumi-engine (D17/D23).

pub mod agent;
pub mod bench;
pub mod config;
pub mod engine;
pub mod models;
pub mod palette;
pub mod secrets;
