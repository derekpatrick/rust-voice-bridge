# Rust Voice Bridge

A high-performance native audio-streaming daemon written in Rust, leveraging Axum and Rodio to instantly render text via Kokoro ONNX and stream audio straight to active audio sinks with zero Python interpreter latency.

## Architecture
- **Web Framework:** Axum (Async REST/Streaming API)
- **Audio Engine:** Rodio (Cross-platform audio playback and sink management)
- **Inference Integration:** Kokoro ONNX speech synthesis renderer
- **Performance:** Native Rust concurrency and memory safety, eliminating Python interpreter overhead in real-time voice synthesis loops.

## Usage

As a high-speed Text-to-Speech (TTS) bridge, the daemon exposes standard REST endpoints for audio synthesis and playback:

### Endpoint
`POST /v1/audio/speech`

### Example Request
```bash
curl -X POST http://127.0.0.1:8880/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "kokoro", "input": "System online and fully operational.", "voice": "default"}'
```
