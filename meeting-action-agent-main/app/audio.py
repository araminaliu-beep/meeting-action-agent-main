"""Local audio transcription and speaker diarization helpers."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import wave
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path
from typing import Any

AUDIO_TRANSCRIPT_DIR = Path(tempfile.gettempdir()) / "meeting-action-agent-audio"
DEFAULT_WHISPER_MODEL = "base"
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"


@dataclass(frozen=True)
class TranscriptionResult:
    transcript: str
    transcript_path: Path
    diarization_engine: str
    diarization_status: str
    diarization_message: str | None = None


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class DiarizationResult:
    turns: list[SpeakerTurn]
    engine: str
    status: str
    message: str | None = None


def transcribe_audio_path(
    audio_path: str | Path,
    *,
    output_dir: str | Path = AUDIO_TRANSCRIPT_DIR,
    whisper_model: str | None = None,
) -> TranscriptionResult:
    """Transcribe an audio file locally with Whisper and label speakers if possible."""
    source_path = Path(audio_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Audio file not found: {source_path}")
    if source_path.stat().st_size == 0:
        raise RuntimeError("Audio file is empty.")

    whisper_payload = _transcribe_with_whisper(source_path, whisper_model)
    segments = _extract_segments(whisper_payload)
    diarization = _diarize_speakers(source_path)

    if diarization.turns:
        transcript = _format_speaker_labeled_transcript(segments, diarization.turns)
    else:
        transcript = _format_transcript_without_diarization(segments, whisper_payload)

    transcript = transcript.strip()
    output_path = _write_transcript_file(source_path, transcript, output_dir)
    return TranscriptionResult(
        transcript=transcript,
        transcript_path=output_path,
        diarization_engine=diarization.engine,
        diarization_status=diarization.status,
        diarization_message=diarization.message,
    )


def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str,
    *,
    output_dir: str | Path = AUDIO_TRANSCRIPT_DIR,
    whisper_model: str | None = None,
) -> TranscriptionResult:
    """Persist uploaded audio bytes, then run local transcription and diarization."""
    if not audio_bytes:
        raise RuntimeError("Uploaded audio file is empty.")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    audio_path = output_path / _safe_audio_filename(filename)
    audio_path.write_bytes(audio_bytes)
    return transcribe_audio_path(
        audio_path,
        output_dir=output_path,
        whisper_model=whisper_model,
    )


def _transcribe_with_whisper(
    audio_path: Path, whisper_model: str | None
) -> dict[str, Any]:
    try:
        import whisper
    except ImportError as exc:
        raise RuntimeError(
            "Audio transcription requires OpenAI Whisper. Install dependencies with "
            "agents-cli install or uv sync."
        ) from exc

    _configure_whisper_audio_loader(whisper)
    model_name = whisper_model or os.getenv("WHISPER_MODEL", DEFAULT_WHISPER_MODEL)
    model = whisper.load_model(model_name)
    return model.transcribe(str(audio_path), verbose=False)


def _configure_whisper_audio_loader(whisper_module: Any) -> None:
    if shutil.which("ffmpeg"):
        return

    ffmpeg_exe = _bundled_ffmpeg_exe()
    if ffmpeg_exe:
        whisper_module.audio.load_audio = _make_ffmpeg_audio_loader(ffmpeg_exe)
        return

    whisper_module.audio.load_audio = _load_wav_audio_without_ffmpeg


def _bundled_ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg
    except ImportError:
        return None

    return imageio_ffmpeg.get_ffmpeg_exe()


def _make_ffmpeg_audio_loader(ffmpeg_exe: str):
    def load_audio(file: str, sr: int = 16000):
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("Whisper audio loading requires numpy.") from exc

        command = [
            ffmpeg_exe,
            "-nostdin",
            "-threads",
            "0",
            "-i",
            file,
            "-f",
            "s16le",
            "-ac",
            "1",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sr),
            "-",
        ]
        try:
            output = subprocess.run(command, capture_output=True, check=True).stdout
        except subprocess.CalledProcessError as exc:
            error = exc.stderr.decode(errors="replace")
            raise RuntimeError(f"Failed to load audio: {error}") from exc
        return np.frombuffer(output, np.int16).flatten().astype(np.float32) / 32768.0

    return load_audio


def _load_wav_audio_without_ffmpeg(file: str, sr: int = 16000):
    if not file.lower().endswith(".wav"):
        raise RuntimeError(
            "Audio decoding requires ffmpeg for non-WAV files. Install ffmpeg or "
            "run `uv add imageio-ffmpeg` to use the bundled decoder."
        )

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Whisper audio loading requires numpy.") from exc

    try:
        with wave.open(file, "rb") as audio_file:
            sample_rate = audio_file.getframerate()
            channel_count = audio_file.getnchannels()
            sample_width = audio_file.getsampwidth()
            frames = audio_file.readframes(audio_file.getnframes())
    except wave.Error as exc:
        raise RuntimeError(
            "This WAV file could not be decoded without ffmpeg. Install ffmpeg or "
            "run `uv add imageio-ffmpeg` to use the bundled decoder."
        ) from exc

    audio = _pcm_bytes_to_float32(frames, sample_width, np)
    if channel_count > 1:
        audio = audio.reshape(-1, channel_count).mean(axis=1)
    if sample_rate != sr:
        audio = _resample_audio(audio, sample_rate, sr, np)
    return audio.astype(np.float32)


def _pcm_bytes_to_float32(frames: bytes, sample_width: int, np: Any):
    if sample_width == 1:
        return (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128) / 128
    if sample_width == 2:
        return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768
    if sample_width == 4:
        return np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648
    raise RuntimeError(
        f"Unsupported WAV sample width: {sample_width} bytes. Install ffmpeg or "
        "run `uv add imageio-ffmpeg` to use the bundled decoder."
    )


def _resample_audio(audio: Any, source_rate: int, target_rate: int, np: Any):
    if len(audio) == 0:
        return audio

    duration = len(audio) / source_rate
    target_length = max(1, int(duration * target_rate))
    source_positions = np.linspace(0, len(audio) - 1, num=len(audio))
    target_positions = np.linspace(0, len(audio) - 1, num=target_length)
    return np.interp(target_positions, source_positions, audio).astype(np.float32)


def _diarize_speakers(audio_path: Path) -> DiarizationResult:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    if not token:
        return DiarizationResult(
            turns=[],
            engine="unavailable",
            status="not_configured",
            message=(
                "Speaker diarization requires HF_TOKEN or HUGGINGFACE_TOKEN for "
                f"{DIARIZATION_MODEL}."
            ),
        )

    try:
        _ensure_torchaudio_pyannote_compat()
        from pyannote.audio import Pipeline
    except ImportError:
        return DiarizationResult(
            turns=[],
            engine="unavailable",
            status="dependency_missing",
            message=(
                "Speaker diarization requires pyannote.audio. Install dependencies "
                "with agents-cli install or uv sync."
            ),
        )
    except Exception as exc:
        return DiarizationResult(
            turns=[],
            engine="unavailable",
            status="dependency_failed",
            message=_diarization_error_message(exc),
        )

    try:
        pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, use_auth_token=token)
    except Exception as exc:
        return DiarizationResult(
            turns=[],
            engine=DIARIZATION_MODEL,
            status="model_load_failed",
            message=_diarization_error_message(exc),
        )

    if pipeline is None:
        return DiarizationResult(
            turns=[],
            engine=DIARIZATION_MODEL,
            status="model_load_failed",
            message=(
                f"Could not load {DIARIZATION_MODEL}. Make sure your Hugging Face "
                "account has accepted the model terms and your token has access."
            ),
        )

    try:
        diarization = pipeline(_load_audio_for_diarization(audio_path))
    except Exception as exc:
        return DiarizationResult(
            turns=[],
            engine=DIARIZATION_MODEL,
            status="runtime_failed",
            message=_diarization_error_message(exc),
        )

    try:
        turns: list[SpeakerTurn] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            turns.append(
                SpeakerTurn(
                    start=float(turn.start),
                    end=float(turn.end),
                    speaker=_display_speaker(str(speaker)),
                )
            )
    except Exception as exc:
        return DiarizationResult(
            turns=[],
            engine=DIARIZATION_MODEL,
            status="runtime_failed",
            message=_diarization_error_message(exc),
        )

    return DiarizationResult(
        turns=turns,
        engine=DIARIZATION_MODEL,
        status="ok" if turns else "no_speakers_detected",
        message=None if turns else "Speaker diarization completed but found no speakers.",
    )


def _load_audio_for_diarization(audio_path: Path) -> dict[str, Any]:
    try:
        import torch
        import whisper
    except ImportError as exc:
        raise RuntimeError("Speaker diarization requires torch and OpenAI Whisper.") from exc

    _configure_whisper_audio_loader(whisper)
    samples = whisper.audio.load_audio(str(audio_path))
    waveform = torch.from_numpy(samples).unsqueeze(0)
    return {"waveform": waveform, "sample_rate": 16000}


def _ensure_torchaudio_pyannote_compat() -> None:
    try:
        import torchaudio
    except ImportError:
        return

    if not hasattr(torchaudio, "AudioMetaData"):
        torchaudio.AudioMetaData = namedtuple(  # type: ignore[attr-defined]
            "AudioMetaData",
            ["sample_rate", "num_frames", "num_channels", "bits_per_sample", "encoding"],
            defaults=[0, 0, 0, 0, "UNKNOWN"],
        )

    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]

    if not hasattr(torchaudio, "info"):
        torchaudio.info = _torchaudio_info_compat  # type: ignore[attr-defined]


def _torchaudio_info_compat(file: str | Path, backend: str | None = None) -> Any:
    try:
        import torchaudio
    except ImportError as exc:
        raise RuntimeError("torchaudio is required for speaker diarization.") from exc

    with wave.open(str(file), "rb") as audio_file:
        return torchaudio.AudioMetaData(  # type: ignore[attr-defined]
            sample_rate=audio_file.getframerate(),
            num_frames=audio_file.getnframes(),
            num_channels=audio_file.getnchannels(),
            bits_per_sample=audio_file.getsampwidth() * 8,
            encoding="PCM_S",
        )


def _diarization_error_message(exc: Exception) -> str:
    message = str(exc).strip() or exc.__class__.__name__
    lowered = message.lower()
    if "401" in message or "403" in message or "gated" in lowered:
        return (
            f"Could not access {DIARIZATION_MODEL}. Accept the model terms on "
            "Hugging Face and set HF_TOKEN or HUGGINGFACE_TOKEN to a token with access."
        )
    return message


def _extract_segments(whisper_payload: dict[str, Any]) -> list[dict[str, Any]]:
    segments = whisper_payload.get("segments")
    if isinstance(segments, list) and segments:
        return [
            {
                "start": float(segment.get("start", 0.0)),
                "end": float(segment.get("end", 0.0)),
                "text": str(segment.get("text", "")).strip(),
            }
            for segment in segments
            if str(segment.get("text", "")).strip()
        ]

    text = str(whisper_payload.get("text", "")).strip()
    return [{"start": 0.0, "end": 0.0, "text": text}] if text else []


def _format_speaker_labeled_transcript(
    segments: list[dict[str, Any]], turns: list[SpeakerTurn]
) -> str:
    lines: list[str] = []
    current_speaker: str | None = None
    current_text: list[str] = []

    for segment in segments:
        speaker = _speaker_for_segment(segment, turns)
        text = str(segment["text"]).strip()
        if not text:
            continue
        if speaker != current_speaker and current_text:
            lines.append(f"{current_speaker}: {' '.join(current_text)}")
            current_text = []
        current_speaker = speaker
        current_text.append(text)

    if current_text:
        lines.append(f"{current_speaker}: {' '.join(current_text)}")
    return "\n".join(lines)


def _format_transcript_without_diarization(
    segments: list[dict[str, Any]], whisper_payload: dict[str, Any]
) -> str:
    if segments:
        return "\n".join(
            f"Speaker 1: {str(segment['text']).strip()}"
            for segment in segments
            if str(segment["text"]).strip()
        )
    return str(whisper_payload.get("text", "")).strip()


def _speaker_for_segment(segment: dict[str, Any], turns: list[SpeakerTurn]) -> str:
    midpoint = (float(segment["start"]) + float(segment["end"])) / 2
    for turn in turns:
        if turn.start <= midpoint <= turn.end:
            return turn.speaker

    overlapping = max(
        turns,
        key=lambda turn: _overlap_seconds(
            float(segment["start"]), float(segment["end"]), turn.start, turn.end
        ),
        default=None,
    )
    return overlapping.speaker if overlapping else "Speaker 1"


def _overlap_seconds(
    start_a: float, end_a: float, start_b: float, end_b: float
) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def _display_speaker(raw_speaker: str) -> str:
    digits = "".join(char for char in raw_speaker if char.isdigit())
    if digits:
        return f"Speaker {int(digits) + 1}"
    return raw_speaker.replace("_", " ").title()


def _write_transcript_file(
    audio_path: Path, transcript: str, output_dir: str | Path
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    transcript_path = output_path / f"{audio_path.stem}.transcript.txt"
    transcript_path.write_text(transcript, encoding="utf-8")
    return transcript_path


def _safe_audio_filename(filename: str) -> str:
    path = Path(filename or "meeting-audio")
    suffix = path.suffix or ".audio"
    stem = "".join(
        char if char.isalnum() or char in {"-", "_"} else "-"
        for char in path.stem
    ).strip("-")
    return f"{stem or 'meeting-audio'}{suffix}"
