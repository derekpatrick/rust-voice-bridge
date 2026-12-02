use ort::{
    session::{builder::GraphOptimizationLevel, Session},
    value::Tensor,
};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::process::Command;
use std::sync::Mutex;
use zip::ZipArchive;

pub struct KokoroEngine {
    session: Mutex<Session>,
    voices: HashMap<String, Vec<f32>>, // Each voice is 510 * 256 f32s
    vocab: HashMap<char, i64>,
}

impl KokoroEngine {
    pub fn new(model_path: &str, voices_path: &str) -> Result<Self, String> {
        let env = ort::init_from("/home/derek/.openclaw/workspace/venv-kokoro/lib/python3.13/site-packages/onnxruntime/capi/libonnxruntime.so.1.31.1").map_err(|e| format!("ORT dylib load error: {e}"))?.with_name("kokoro").build().map_err(|e| format!("ORT env error: {e}"))?;
        let session = Session::builder(&env)
            .map_err(|e| format!("ORT session builder error: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("ORT optimization error: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| format!("ORT threads error: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("Failed to load ONNX model {model_path}: {e}"))?;

        let voices = load_npz_voices(voices_path)?;
        let vocab = build_vocab();

        eprintln!(
            "[tts] Loaded native Kokoro ONNX model and {} voices into RAM",
            voices.len()
        );

        Ok(Self {
            session: Mutex::new(session),
            voices,
            vocab,
        })
    }

    pub fn synthesize(&self, text: &str, voice_name: &str, speed: f32) -> Result<Vec<f32>, String> {
        let phonemes = phonemize_espeak(text)?;
        let mut tokens: Vec<i64> = phonemes
            .chars()
            .filter_map(|c| self.vocab.get(&c).copied())
            .take(508)
            .collect();

        if tokens.is_empty() {
            return Err("No valid phonemes produced for input text".to_string());
        }

        let style_idx = tokens.len().min(509);
        let voice_data = self
            .voices
            .get(voice_name)
            .or_else(|| self.voices.get("bm_george"))
            .ok_or_else(|| format!("Voice '{voice_name}' not found"))?;

        let offset = style_idx * 256;
        let style_slice = voice_data[offset..offset + 256].to_vec();

        // Pad token sequence with leading and trailing 0s as expected by Kokoro v1.0
        let mut padded_tokens = Vec::with_capacity(tokens.len() + 2);
        padded_tokens.push(0);
        padded_tokens.append(&mut tokens);
        padded_tokens.push(0);

        let seq_len = padded_tokens.len();
        let input_ids = Tensor::from_array(([1usize, seq_len], padded_tokens))
            .map_err(|e| format!("input_ids tensor error: {e}"))?;
        let style = Tensor::from_array(([1usize, 256usize], style_slice))
            .map_err(|e| format!("style tensor error: {e}"))?;
        let speed_tensor = Tensor::from_array(([1usize], vec![speed]))
            .map_err(|e| format!("speed tensor error: {e}"))?;

        let mut session = self.session.lock().map_err(|_| "Session mutex poisoned")?;
        let outputs = session
            .run(ort::inputs![
                "input_ids" => input_ids,
                "style" => style,
                "speed" => speed_tensor
            ])
            .map_err(|e| format!("ONNX inference failed: {e}"))?;

        let (_shape, waveform) = outputs["waveform"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Failed to extract waveform tensor: {e}"))?;

        Ok(waveform.to_vec())
    }
}

fn phonemize_espeak(text: &str) -> Result<String, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("Empty input text".to_string());
    }
    let output = Command::new("espeak-ng")
        .args(["-q", "--ipa=3", "-v", "en-us", trimmed])
        .output()
        .map_err(|e| format!("Failed to run espeak-ng: {e}"))?;

    if !output.status.success() {
        return Err(format!(
            "espeak-ng failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    // Normalize whitespace/newlines emitted by espeak-ng across sentences
    let ipa = String::from_utf8_lossy(&output.stdout);
    let normalized = ipa.split_whitespace().collect::<Vec<_>>().join(" ");
    Ok(normalized)
}

fn load_npz_voices(path: &str) -> Result<HashMap<String, Vec<f32>>, String> {
    let file = File::open(path).map_err(|e| format!("Cannot open voices archive {path}: {e}"))?;
    let mut archive =
        ZipArchive::new(file).map_err(|e| format!("Invalid .npz zip archive {path}: {e}"))?;

    let mut voices = HashMap::new();
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Zip entry read error: {e}"))?;
        let name = entry.name().to_string();
        if !name.ends_with(".npy") {
            continue;
        }

        let mut buf = Vec::with_capacity(entry.size() as usize);
        entry
            .read_to_end(&mut buf)
            .map_err(|e| format!("Failed reading {name}: {e}"))?;

        // Parse NumPy v1.0/v2.0 header to skip straight to raw little-endian f32 payload
        if buf.len() < 12 || &buf[0..6] != b"\x93NUMPY" {
            continue;
        }
        let major = buf[6];
        let header_len = if major == 1 {
            u16::from_le_bytes([buf[8], buf[9]]) as usize + 10
        } else {
            u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize + 12
        };

        if buf.len() < header_len {
            continue;
        }

        let raw_floats = &buf[header_len..];
        let mut floats = Vec::with_capacity(raw_floats.len() / 4);
        for chunk in raw_floats.chunks_exact(4) {
            floats.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        let voice_key = name.trim_end_matches(".npy").to_string();
        voices.insert(voice_key, floats);
    }

    Ok(voices)
}

fn build_vocab() -> HashMap<char, i64> {
    let pairs: &[(char, i64)] = &[
        (';', 1), (':', 2), (',', 3), ('.', 4), ('!', 5), ('?', 6), ('—', 9), ('…', 10),
        ('"', 11), ('(', 12), (')', 13), ('“', 14), ('”', 15), (' ', 16), ('\u{0303}', 17),
        ('ʣ', 18), ('ʥ', 19), ('ʦ', 20), ('ʨ', 21), ('ᵝ', 22), ('ꭧ', 23), ('A', 24),
        ('I', 25), ('O', 31), ('Q', 33), ('S', 35), ('T', 36), ('W', 39), ('Y', 41),
        ('ᵊ', 42), ('a', 43), ('b', 44), ('c', 45), ('d', 46), ('e', 47), ('f', 48),
        ('h', 50), ('i', 51), ('j', 52), ('k', 53), ('l', 54), ('m', 55), ('n', 56),
        ('o', 57), ('p', 58), ('q', 59), ('r', 60), ('s', 61), ('t', 62), ('u', 63),
        ('v', 64), ('w', 65), ('x', 66), ('y', 67), ('z', 68), ('ɑ', 69), ('ɐ', 70),
        ('ɒ', 71), ('æ', 72), ('β', 75), ('ɔ', 76), ('ɕ', 77), ('ç', 78), ('ɖ', 80),
        ('ð', 81), ('ʤ', 82), ('ə', 83), ('ɚ', 85), ('ɛ', 86), ('ɜ', 87), ('ɟ', 90),
        ('ɡ', 92), ('ɥ', 99), ('ɨ', 101), ('ɪ', 102), ('ʝ', 103), ('ɯ', 110), ('ɰ', 111),
        ('ŋ', 112), ('ɳ', 113), ('ɲ', 114), ('ɴ', 115), ('ø', 116), ('ɸ', 118), ('θ', 119),
        ('œ', 120), ('ɹ', 123), ('ɾ', 125), ('ɻ', 126), ('ʁ', 128), ('ɽ', 129), ('ʂ', 130),
        ('ʃ', 131), ('ʈ', 132), ('ʧ', 133), ('ʊ', 135), ('ʋ', 136), ('ʌ', 138), ('ɣ', 139),
        ('ɤ', 140), ('χ', 142), ('ʎ', 143), ('ʒ', 147), ('ʔ', 148), ('ˈ', 156), ('ˌ', 157),
        ('ː', 158), ('ʰ', 162), ('ʲ', 164), ('↓', 169), ('→', 171), ('↗', 172), ('↘', 173),
        ('ᵻ', 177),
    ];
    pairs.iter().copied().collect()
}
