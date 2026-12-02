use axum::{
    extract::{Json, State},
    http::StatusCode,
    routing::post,
    Router,
};
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Instant;

mod audio_sink;
mod tts;

use audio_sink::AudioBridge;
use tts::KokoroEngine;

struct AppState {
    audio: AudioBridge,
    engine: KokoroEngine,
}

#[derive(Deserialize)]
struct TTSRequest {
    text: String,
    #[serde(default = "default_voice")]
    voice: String,
    #[serde(default = "default_speed")]
    speed: f32,
    #[serde(default)]
    interrupt: bool,
}

fn default_voice() -> String {
    "bm_george".to_string()
}

fn default_speed() -> f32 {
    1.0
}

#[derive(Serialize)]
struct TTSResponse {
    status: String,
    sample_rate: u32,
    first_chunk_ms: u128,
    total_chunks: usize,
}

/// Strips Markdown formatting and bracketed tags (e.g. [NBC News]) for clean speech.
fn clean_for_tts(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_brackets = false;

    for ch in raw.chars() {
        match ch {
            '[' => in_brackets = true,
            ']' => in_brackets = false,
            '#' | '*' | '_' | '`' => {}
            _ if !in_brackets => out.push(ch),
            _ => {}
        }
    }
    out
}

/// Splits text into natural spoken sentences without breaking decimals or common abbreviations.
fn split_sentences(text: &str) -> Vec<String> {
    let cleaned = clean_for_tts(text);
    let mut sentences = Vec::new();
    let abbreviations = [
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "ave", "blvd", "gen", "gov", "sen",
        "rep", "vs", "etc", "u.s", "a.m", "p.m",
    ];

    for line in cleaned.lines() {
        let trimmed_line = line.trim().trim_start_matches('-').trim();
        if trimmed_line.is_empty() {
            continue;
        }

        let chars: Vec<char> = trimmed_line.chars().collect();
        let mut start = 0;

        for i in 0..chars.len() {
            let c = chars[i];
            if c == '.' || c == '!' || c == '?' {
                let prev = if i > 0 { Some(chars[i - 1]) } else { None };
                let next = chars.get(i + 1).copied();

                // Skip decimal points like 32.5 or 1.0
                if c == '.'
                    && prev.map(|p| p.is_ascii_digit()).unwrap_or(false)
                    && next.map(|n| n.is_ascii_digit()).unwrap_or(false)
                {
                    continue;
                }

                // Only split if punctuation is at end of line or followed by whitespace
                let end_of_sentence = next.map(|n| n.is_whitespace()).unwrap_or(true);
                if !end_of_sentence {
                    continue;
                }

                let candidate: String = chars[start..=i].iter().collect();
                let candidate_trimmed = candidate.trim();

                // Skip common abbreviations like "Dr." or "U.S."
                if c == '.' {
                    let last_word = candidate_trimmed
                        .trim_end_matches('.')
                        .split_whitespace()
                        .last()
                        .unwrap_or("")
                        .to_lowercase();
                    if abbreviations.contains(&last_word.as_str()) {
                        continue;
                    }
                }

                if !candidate_trimmed.is_empty() {
                    sentences.push(candidate_trimmed.to_string());
                    start = i + 1;
                }
            }
        }

        if start < chars.len() {
            let tail: String = chars[start..].iter().collect();
            let tail_trimmed = tail.trim();
            if !tail_trimmed.is_empty() {
                sentences.push(tail_trimmed.to_string());
            }
        }
    }

    sentences
}

async fn generate_speech(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TTSRequest>,
) -> Result<Json<TTSResponse>, StatusCode> {
    let mut chunks = split_sentences(&payload.text);
    if chunks.is_empty() {
        return Err(StatusCode::BAD_REQUEST);
    }

    if payload.interrupt {
        state.audio.stop();
    }

    let total_chunks = chunks.len();
    let first_sentence = chunks.remove(0);
    let voice = payload.voice;
    let speed = payload.speed;

    // 1. Synthesize and immediately play the first sentence for minimum time-to-first-audio
    let start = Instant::now();
    let first_state = state.clone();
    let first_voice = voice.clone();

    let first_samples = tokio::task::spawn_blocking(move || {
        first_state
            .engine
            .synthesize(&first_sentence, &first_voice, speed)
    })
    .await
    .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
    .map_err(|e| {
        eprintln!("[tts] Chunk 1 synthesis error: {e}");
        StatusCode::INTERNAL_SERVER_ERROR
    })?;

    let first_chunk_ms = start.elapsed().as_millis();
    state.audio.play_pcm(first_samples, 1, 24000);

    // 2. Synthesize remaining sentences sequentially in the background into the FIFO audio sink
    if !chunks.is_empty() {
        let bg_state = state.clone();
        tokio::spawn(async move {
            for (idx, sentence) in chunks.into_iter().enumerate() {
                let worker_state = bg_state.clone();
                let worker_voice = voice.clone();
                let res = tokio::task::spawn_blocking(move || {
                    worker_state
                        .engine
                        .synthesize(&sentence, &worker_voice, speed)
                })
                .await;

                match res {
                    Ok(Ok(samples)) => {
                        bg_state.audio.play_pcm(samples, 1, 24000);
                    }
                    Ok(Err(e)) => {
                        eprintln!("[tts] Background chunk {} error: {e}", idx + 2);
                    }
                    Err(e) => {
                        eprintln!("[tts] Background task panic on chunk {}: {e}", idx + 2);
                    }
                }
            }
        });
    }

    Ok(Json(TTSResponse {
        status: "success".to_string(),
        sample_rate: 24000,
        first_chunk_ms,
        total_chunks,
    }))
}

async fn stop_speech(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    state.audio.stop();
    Json(serde_json::json!({"status": "stopped"}))
}

#[tokio::main]
async fn main() {
    let audio = AudioBridge::new().expect("Failed to initialize AudioBridge");
    let engine = KokoroEngine::new(
        "/home/derek/.openclaw/workspace/kokoro-v1.0.onnx",
        "/home/derek/.openclaw/workspace/voices-v1.0.bin",
    )
    .expect("Failed to initialize native KokoroEngine");

    let state = Arc::new(AppState { audio, engine });

    let app = Router::new()
        .route("/v1/audio/speech", post(generate_speech))
        .route("/v1/audio/stop", post(stop_speech))
        .with_state(state);

    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8880);
    println!("Pure Rust chunked AudioBridge running on http://{}", addr);
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}
