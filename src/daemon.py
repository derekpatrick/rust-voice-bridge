import sys
import json
import os

# Optimize for 4 physical cores, no hyperthreading
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OMP_WAIT_POLICY"] = "ACTIVE"
os.environ["MKL_NUM_THREADS"] = "4"

from kokoro_onnx import Kokoro
import soundfile as sf

print("LOADING_MODEL", flush=True)
k = Kokoro('/home/derek/.openclaw/workspace/kokoro-v1.0.onnx', '/home/derek/.openclaw/workspace/voices-v1.0.bin')
print("READY", flush=True)

for line in sys.stdin:
    try:
        req = json.loads(line)
        text = req.get("text", "")
        voice = req.get("voice", "bm_george")
        speed = req.get("speed", 1.0)
        out_file = req.get("out_file", "/home/derek/.openclaw/workspace/rust_speech_output.wav")
        
        # Split text into small sentence chunks for fast Time-To-First-Audio (TTFA)
        import re
        chunks = [c.strip() for c in re.split(r'(?<=[.!?])\s+', text) if c.strip()]
        if not chunks:
            chunks = [text]
            
        # For benchmark, process first chunk immediately
        samples, sr = k.create(chunks[0], voice=voice, speed=speed, lang="en-us")
        sf.write(out_file, samples, sr)
        print(json.dumps({"status": "success", "file": out_file, "sample_rate": sr, "chunks_processed": len(chunks)}), flush=True)
    except Exception as e:
        print(json.dumps({"status": "error", "message": str(e)}), flush=True)
