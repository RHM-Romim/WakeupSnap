"""Real-time microphone streaming and transient onset segmentation."""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi

from wakeupsnap.audio.features import HF_CUTOFF_HZ, POST_PEAK_MS, PRE_PEAK_MS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Metadata describing an available microphone input device."""

    index: int
    name: str
    hostapi_name: str
    max_input_channels: int
    default_samplerate: int
    is_default: bool

    @property
    def display_name(self) -> str:
        prefix = "Default — " if self.is_default else ""
        return f"{prefix}{self.name} ({self.hostapi_name})"


@dataclass(frozen=True)
class CandidateTransient:
    """A peak-aligned audio window extracted when an acoustic transient occurs."""

    timestamp: float
    window: np.ndarray
    sample_rate: int
    peak_index: int
    peak_amplitude: float
    hf_peak_amplitude: float
    noise_floor_rms: float


def refresh_audio_backend() -> None:
    """Re-initialize PortAudio so newly toggled Windows audio settings/devices take effect."""
    try:
        import sounddevice as sd

        sd._terminate()
        sd._initialize()
    except Exception as exc:
        logger.debug("Audio backend refresh skipped: %s", exc)


def list_input_devices(reinit: bool = False) -> list[AudioDeviceInfo]:
    """Return reliable microphone input devices (excludes unsupported WDM-KS/loopback entries)."""
    if reinit:
        refresh_audio_backend()
    try:
        import sounddevice as sd
    except Exception as exc:
        logger.warning("sounddevice unavailable: %s", exc)
        return []

    try:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    except Exception as exc:
        logger.warning("Failed to query audio devices: %s", exc)
        return []

    results: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        host_idx = int(dev.get("hostapi", 0))
        host_name = (
            str(hostapis[host_idx].get("name", "Audio"))
            if 0 <= host_idx < len(hostapis)
            else "Audio"
        )
        # WDM-KS streams fail with PaErrorCode -9996/-9999 on shared Windows microphones
        if "wdm-ks" in host_name.lower():
            continue
        name = str(dev.get("name", f"Microphone {idx}"))
        if any(skip in name.lower() for skip in ("pc speaker", "stereo mix")):
            continue
        results.append(
            AudioDeviceInfo(
                index=idx,
                name=name,
                hostapi_name=host_name,
                max_input_channels=max_in,
                default_samplerate=int(round(float(dev.get("default_samplerate", 44100.0)))),
                is_default=(idx == default_in),
            )
        )
    return results


class TransientSegmenter:
    """Stateful streaming onset detector that extracts peak-aligned 160 ms windows.

    Supports two onset detection modes:
    - ``highpass`` (default): Detects transients on a causal >1200 Hz high-pass
      filtered stream so crisp, quiet finger snaps trigger reliably while
      low-frequency voice fundamentals, breathing, and desk hum are suppressed
      by 20-30 dB before onset gating. The full broadband window is still sliced
      for complete acoustic feature extraction.
    - ``broadband``: Detects transients on the DC-removed broadband stream
      (used when harvesting all voice bursts during 15s voice training).
    """

    def __init__(
        self,
        sample_rate: int = 44100,
        min_peak_threshold: float = 0.006,
        snr_ratio: float = 4.2,
        onset_mode: str = "highpass",
        hp_cutoff_hz: float = HF_CUTOFF_HZ,
        pre_peak_ms: float = PRE_PEAK_MS,
        post_peak_ms: float = POST_PEAK_MS,
        peak_refine_ms: float = 14.0,
        refractory_ms: float = 95.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.min_peak_threshold = float(min_peak_threshold)
        self.snr_ratio = float(snr_ratio)
        self.onset_mode = onset_mode
        self.hp_cutoff_hz = float(hp_cutoff_hz)

        self.pre_samples = max(1, int(round((pre_peak_ms / 1000.0) * self.sample_rate)))
        self.post_samples = max(1, int(round((post_peak_ms / 1000.0) * self.sample_rate)))
        self.window_samples = self.pre_samples + self.post_samples
        self.peak_refine_samples = max(1, int(round((peak_refine_ms / 1000.0) * self.sample_rate)))
        self.refractory_samples = max(1, int(round((refractory_ms / 1000.0) * self.sample_rate)))

        nyquist = 0.5 * self.sample_rate
        norm_cut = min(max(self.hp_cutoff_hz / nyquist, 1e-4), 0.45)
        self._hp_b, self._hp_a = butter(2, norm_cut, btype="highpass")
        self._hp_zi = lfilter_zi(self._hp_b, self._hp_a) * 0.0

        self._buffer_capacity = self.window_samples * 4
        # Preallocated circular ring buffer: zero per-chunk array reallocation
        self._ring = np.zeros(self._buffer_capacity, dtype=np.float64)
        self._ring_write_pos = 0
        self._ring_filled = 0
        self._total_samples = 0

        self.noise_floor_rms: float = 0.002
        self._dc_prev_x: float = 0.0

        self._capturing: bool = False
        self._onset_abs_sample: int = 0
        self._peak_abs_sample: int = 0
        self._peak_value: float = 0.0
        self._last_emit_abs_sample: int = -self.refractory_samples * 2

    def reset(self) -> None:
        """Reset all internal buffers and filter states."""
        self._ring.fill(0.0)
        self._ring_write_pos = 0
        self._ring_filled = 0
        self._total_samples = 0
        self.noise_floor_rms = 0.002
        self._dc_prev_x = 0.0
        self._hp_zi = lfilter_zi(self._hp_b, self._hp_a) * 0.0
        self._capturing = False
        self._onset_abs_sample = 0
        self._peak_abs_sample = 0
        self._peak_value = 0.0
        self._last_emit_abs_sample = -self.refractory_samples * 2

    def _ring_append(self, samples: np.ndarray) -> None:
        n = samples.size
        cap = self._buffer_capacity
        if n >= cap:
            self._ring[:] = samples[-cap:]
            self._ring_write_pos = 0
            self._ring_filled = cap
            return
        first = min(n, cap - self._ring_write_pos)
        self._ring[self._ring_write_pos : self._ring_write_pos + first] = samples[:first]
        rem = n - first
        if rem > 0:
            self._ring[:rem] = samples[first:]
        self._ring_write_pos = (self._ring_write_pos + n) % cap
        self._ring_filled = min(cap, self._ring_filled + n)

    def _ring_slice(self, abs_start: int, abs_end: int) -> np.ndarray:
        """Extract ``[abs_start, abs_end)`` from the ring buffer, zero-padding out-of-range edges."""
        length = abs_end - abs_start
        if length <= 0:
            return np.zeros(0, dtype=np.float64)
        oldest_abs = self._total_samples - self._ring_filled
        out = np.zeros(length, dtype=np.float64)
        valid_start = max(abs_start, oldest_abs)
        valid_end = min(abs_end, self._total_samples)
        if valid_end <= valid_start:
            return out

        cap = self._buffer_capacity
        count = valid_end - valid_start
        # Position of valid_start inside the circular buffer
        ring_start = (self._ring_write_pos - (self._total_samples - valid_start)) % cap
        out_offset = valid_start - abs_start
        first = min(count, cap - ring_start)
        out[out_offset : out_offset + first] = self._ring[ring_start : ring_start + first]
        rem = count - first
        if rem > 0:
            out[out_offset + first : out_offset + count] = self._ring[:rem]
        return out

    def _dc_block(self, chunk: np.ndarray) -> np.ndarray:
        if chunk.size == 0:
            return chunk
        mean_val = float(np.mean(chunk))
        self._dc_prev_x = 0.92 * self._dc_prev_x + 0.08 * mean_val
        return chunk - self._dc_prev_x

    def process_chunk(
        self,
        chunk: np.ndarray,
        timestamp: float | None = None,
    ) -> list[CandidateTransient]:
        """Feed a new audio block and return any completed candidate transients."""
        if chunk.size == 0:
            return []

        now = time.monotonic() if timestamp is None else float(timestamp)
        samples = self._dc_block(np.asarray(chunk, dtype=np.float64).reshape(-1))
        hf_samples, self._hp_zi = lfilter(self._hp_b, self._hp_a, samples, zi=self._hp_zi)

        detect_sig = hf_samples if self.onset_mode == "highpass" else samples
        chunk_start_abs = self._total_samples
        self._total_samples += samples.size

        # Store full broadband audio in preallocated ring buffer (zero reallocation)
        self._ring_append(samples)

        # Update adaptive noise floor on the detection band
        chunk_rms = float(np.sqrt(np.mean(detect_sig * detect_sig)))
        if not self._capturing:
            if chunk_rms < self.noise_floor_rms * 2.2:
                self.noise_floor_rms = 0.93 * self.noise_floor_rms + 0.07 * chunk_rms
            else:
                self.noise_floor_rms = 0.995 * self.noise_floor_rms + 0.005 * chunk_rms
            self.noise_floor_rms = max(0.0002, min(0.15, self.noise_floor_rms))

        dynamic_threshold = max(self.min_peak_threshold, self.noise_floor_rms * self.snr_ratio)
        abs_detect = np.abs(detect_sig)
        emitted: list[CandidateTransient] = []

        cursor = 0
        while cursor < samples.size:
            abs_cursor = chunk_start_abs + cursor

            if not self._capturing:
                min_start = self._last_emit_abs_sample + self.refractory_samples
                if abs_cursor < min_start:
                    cursor += min_start - abs_cursor
                    continue

                sub = abs_detect[cursor:]
                hits = np.flatnonzero(sub >= dynamic_threshold)
                if hits.size == 0:
                    break

                hit_idx = cursor + int(hits[0])
                hit_abs = chunk_start_abs + hit_idx

                self._capturing = True
                self._onset_abs_sample = hit_abs
                self._peak_abs_sample = hit_abs
                self._peak_value = float(abs_detect[hit_idx])
                cursor = hit_idx + 1
            else:
                refine_end_abs = self._onset_abs_sample + self.peak_refine_samples
                if abs_cursor < refine_end_abs:
                    refine_slice_end = min(samples.size, refine_end_abs - chunk_start_abs)
                    if refine_slice_end > cursor:
                        sub = abs_detect[cursor:refine_slice_end]
                        local_max_rel = int(np.argmax(sub))
                        local_max_val = float(sub[local_max_rel])
                        if local_max_val > self._peak_value:
                            self._peak_value = local_max_val
                            self._peak_abs_sample = chunk_start_abs + cursor + local_max_rel
                        cursor = refine_slice_end

                needed_end_abs = self._peak_abs_sample + self.post_samples
                if self._total_samples >= needed_end_abs:
                    win_start_abs = self._peak_abs_sample - self.pre_samples
                    window = self._ring_slice(win_start_abs, needed_end_abs)

                    broadband_peak = float(np.max(np.abs(window))) if window.size else 0.0
                    hf_peak = (
                        self._peak_value
                        if self.onset_mode == "highpass"
                        else float(np.max(np.abs(hf_samples)))
                    )
                    peak_age_sec = max(
                        0.0, (self._total_samples - self._peak_abs_sample) / self.sample_rate
                    )
                    emitted.append(
                        CandidateTransient(
                            timestamp=now - peak_age_sec,
                            window=window,
                            sample_rate=self.sample_rate,
                            peak_index=self.pre_samples,
                            peak_amplitude=broadband_peak,
                            hf_peak_amplitude=hf_peak,
                            noise_floor_rms=self.noise_floor_rms,
                        )
                    )
                    self._last_emit_abs_sample = self._peak_abs_sample
                    self._capturing = False
                    next_abs = self._peak_abs_sample + self.refractory_samples
                    cursor = max(cursor, next_abs - chunk_start_abs)
                else:
                    break

        return emitted


class AudioStreamEngine:
    """Manages a non-blocking ``sounddevice.InputStream`` and worker processing thread."""

    def __init__(
        self,
        sample_rate: int = 44100,
        block_size: int = 512,
        device_index: int | None = None,
        min_peak_threshold: float = 0.006,
        snr_ratio: float = 4.2,
        onset_mode: str = "highpass",
        on_transient: Callable[[CandidateTransient], None] | None = None,
        on_level: Callable[[float, float], None] | None = None,
        on_raw_chunk: Callable[[np.ndarray, int], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.requested_sample_rate = int(sample_rate)
        self.actual_sample_rate = int(sample_rate)
        self.block_size = int(block_size)
        self.device_index = device_index
        self.min_peak_threshold = float(min_peak_threshold)
        self.snr_ratio = float(snr_ratio)
        self.onset_mode = onset_mode

        self.on_transient = on_transient
        self.on_level = on_level
        self.on_raw_chunk = on_raw_chunk
        self.on_error = on_error

        self._queue: queue.Queue[tuple[np.ndarray, float]] = queue.Queue(maxsize=128)
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._stream: object | None = None
        self._segmenter: TransientSegmenter | None = None
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> int:
        """Start capturing microphone audio. Returns the actual sample rate used."""
        if self._running:
            return self.actual_sample_rate

        import sounddevice as sd

        self._stop_event.clear()
        self._drain_queue()

        sr = self._resolve_sample_rate(sd, self.device_index)
        self.actual_sample_rate = sr
        self._segmenter = TransientSegmenter(
            sample_rate=sr,
            min_peak_threshold=self.min_peak_threshold,
            snr_ratio=self.snr_ratio,
            onset_mode=self.onset_mode,
        )

        def _audio_callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
            if status:
                logger.debug("Audio stream status: %s", status)
            mono = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
            ts = time.monotonic()
            try:
                self._queue.put_nowait((mono, ts))
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self._queue.put_nowait((mono, ts))
                except queue.Empty:
                    pass

        try:
            stream = sd.InputStream(
                device=self.device_index,
                channels=1,
                samplerate=sr,
                blocksize=self.block_size,
                dtype="float32",
                callback=_audio_callback,
            )
            stream.start()
        except Exception as first_exc:
            # Windows invalidates device handles when Audio Enhancements are toggled.
            # Refresh PortAudio and retry on the system default input before failing.
            logger.warning("Primary device open failed (%s); refreshing audio backend and retrying default mic", first_exc)
            refresh_audio_backend()
            try:
                sr = self._resolve_sample_rate(sd, None)
                self.actual_sample_rate = sr
                self.device_index = None
                self._segmenter = TransientSegmenter(
                    sample_rate=sr,
                    min_peak_threshold=self.min_peak_threshold,
                    snr_ratio=self.snr_ratio,
                    onset_mode=self.onset_mode,
                )
                stream = sd.InputStream(
                    device=None,
                    channels=1,
                    samplerate=sr,
                    blocksize=self.block_size,
                    dtype="float32",
                    callback=_audio_callback,
                )
                stream.start()
            except Exception as exc:
                msg = f"Unable to open microphone stream: {exc}"
                logger.error(msg)
                if self.on_error:
                    self.on_error(msg)
                raise RuntimeError(msg) from exc

        self._stream = stream
        self._running = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="WakeupSnap-AudioWorker",
            daemon=True,
        )
        self._worker_thread.start()
        return sr

    def stop(self) -> None:
        """Stop audio capture and join the worker thread cleanly."""
        if not self._running:
            return
        self._running = False
        self._stop_event.set()

        if self._stream is not None:
            try:
                self._stream.stop()  # type: ignore[attr-defined]
                self._stream.close()  # type: ignore[attr-defined]
            except Exception as exc:
                logger.debug("Error closing audio stream: %s", exc)
            self._stream = None

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self._worker_thread = None
        self._drain_queue()

    def _resolve_sample_rate(self, sd_module: object, device_idx: int | None) -> int:
        try:
            sd_module.check_input_settings(  # type: ignore[attr-defined]
                device=device_idx,
                channels=1,
                samplerate=self.requested_sample_rate,
                dtype="float32",
            )
            return self.requested_sample_rate
        except Exception:
            try:
                dev = sd_module.query_devices(device_idx, "input")  # type: ignore[attr-defined]
                fallback_sr = int(round(float(dev.get("default_samplerate", 44100.0))))
                logger.info(
                    "Sample rate %d unsupported; falling back to device default %d Hz",
                    self.requested_sample_rate,
                    fallback_sr,
                )
                return fallback_sr
            except Exception:
                return 44100

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _worker_loop(self) -> None:
        assert self._segmenter is not None
        last_level_ts = 0.0
        acc_peak = 0.0
        while not self._stop_event.is_set():
            try:
                chunk, ts = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue

            try:
                if self.on_raw_chunk is not None:
                    self.on_raw_chunk(chunk, self.actual_sample_rate)

                if self.on_level is not None:
                    chunk_peak = float(np.max(np.abs(chunk)))
                    acc_peak = max(acc_peak, chunk_peak)
                    # Throttle UI level emissions to ~30 Hz to keep background CPU near zero
                    if ts - last_level_ts >= 0.032:
                        rms = float(np.sqrt(np.mean(chunk * chunk)))
                        self.on_level(rms, acc_peak)
                        last_level_ts = ts
                        acc_peak = 0.0

                candidates = self._segmenter.process_chunk(chunk, timestamp=ts)
                if candidates and self.on_transient is not None:
                    for candidate in candidates:
                        self.on_transient(candidate)
            except Exception as exc:
                logger.exception("Error processing audio chunk: %s", exc)
                if self.on_error:
                    self.on_error(str(exc))
