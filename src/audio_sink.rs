use rodio::{
    buffer::SamplesBuffer,
    cpal::{
        self,
        traits::{DeviceTrait, HostTrait},
    },
    Decoder, OutputStream, OutputStreamHandle, Sink,
};
use std::env;
use std::io::Cursor;
use std::sync::mpsc::{self, Sender};
use std::thread;

pub enum AudioCmd {
    PlayWav(Vec<u8>),
    PlayPcm {
        samples: Vec<f32>,
        channels: u16,
        sample_rate: u32,
    },
    Stop,
    Drain(Sender<()>),
}

#[derive(Clone)]
pub struct AudioBridge {
    tx: Sender<AudioCmd>,
}

fn open_pipewire_output() -> Result<(OutputStream, OutputStreamHandle), String> {
    let host = cpal::default_host();

    if let Ok(devices) = host.output_devices() {
        let device_list: Vec<cpal::Device> = devices.collect();
        for target in ["pipewire", "default"] {
            for dev in &device_list {
                let name = dev.name().unwrap_or_default();
                if name == target {
                    if let Ok(pair) = OutputStream::try_from_device(dev) {
                        eprintln!("[audio_sink] Connected to shared mixer: {name}");
                        return Ok(pair);
                    }
                }
            }
        }
    }

    Err("Could not open 'pipewire' or 'default' ALSA mixer (refusing to lock raw front:0 hardware)".to_string())
}

impl AudioBridge {
    pub fn new() -> Result<Self, String> {
        // Ensure ALSA's pipewire plugin can find the user socket even from background daemons
        if env::var_os("XDG_RUNTIME_DIR").is_none() {
            unsafe { env::set_var("XDG_RUNTIME_DIR", "/run/user/1000"); }
        }

        let (tx, rx) = mpsc::channel::<AudioCmd>();
        let (init_tx, init_rx) = mpsc::channel::<Result<(), String>>();

        thread::spawn(move || {
            let (_stream, stream_handle) = match open_pipewire_output() {
                Ok(pair) => pair,
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };

            let sink = match Sink::try_new(&stream_handle) {
                Ok(s) => {
                    let _ = init_tx.send(Ok(()));
                    s
                }
                Err(e) => {
                    let _ = init_tx.send(Err(format!("Failed to create audio sink: {e}")));
                    return;
                }
            };

            while let Ok(cmd) = rx.recv() {
                match cmd {
                    AudioCmd::PlayWav(bytes) => {
                        if let Ok(source) = Decoder::new(Cursor::new(bytes)) {
                            sink.append(source);
                        }
                    }
                    AudioCmd::PlayPcm {
                        samples,
                        channels,
                        sample_rate,
                    } => {
                        let source = SamplesBuffer::new(channels, sample_rate, samples);
                        sink.append(source);
                    }
                    AudioCmd::Stop => sink.stop(),
                    AudioCmd::Drain(ack) => {
                        sink.sleep_until_end();
                        let _ = ack.send(());
                    }
                }
            }
        });

        init_rx
            .recv()
            .map_err(|_| "Audio thread exited unexpectedly".to_string())??;

        Ok(Self { tx })
    }

    pub fn play_wav(&self, wav_bytes: Vec<u8>) {
        let _ = self.tx.send(AudioCmd::PlayWav(wav_bytes));
    }

    pub fn play_pcm(&self, samples: Vec<f32>, channels: u16, sample_rate: u32) {
        let _ = self.tx.send(AudioCmd::PlayPcm {
            samples,
            channels,
            sample_rate,
        });
    }

    pub fn stop(&self) {
        let _ = self.tx.send(AudioCmd::Stop);
    }

    pub fn wait_until_done(&self) {
        let (ack_tx, ack_rx) = mpsc::channel();
        if self.tx.send(AudioCmd::Drain(ack_tx)).is_ok() {
            let _ = ack_rx.recv();
        }
    }
}
