import struct
import types
import wave

import pytest

from app import audio


class FakeWhisperModel:
    def transcribe(self, path: str, verbose: bool = False) -> dict:
        return {
            "segments": [
                {"start": 0.0, "end": 1.0, "text": "We agreed to launch."},
                {"start": 1.1, "end": 2.0, "text": "I will send notes by Friday."},
            ]
        }


class FakeWhisperModule:
    audio = types.SimpleNamespace(load_audio=None)

    @staticmethod
    def load_model(model_name: str) -> FakeWhisperModel:
        assert model_name == "base"
        return FakeWhisperModel()


def test_transcribe_audio_path_labels_speakers(monkeypatch, tmp_path) -> None:
    audio_path = tmp_path / "meeting.wav"
    audio_path.write_bytes(b"fake audio")

    monkeypatch.setitem(__import__("sys").modules, "whisper", FakeWhisperModule)
    monkeypatch.setattr(
        audio,
        "_diarize_speakers",
        lambda path: audio.DiarizationResult(
            turns=[
                audio.SpeakerTurn(start=0.0, end=1.0, speaker="Speaker 1"),
                audio.SpeakerTurn(start=1.1, end=2.0, speaker="Speaker 2"),
            ],
            engine=audio.DIARIZATION_MODEL,
            status="ok",
        ),
    )

    result = audio.transcribe_audio_path(audio_path, output_dir=tmp_path)

    assert result.transcript == (
        "Speaker 1: We agreed to launch.\n"
        "Speaker 2: I will send notes by Friday."
    )
    assert result.transcript_path.read_text(encoding="utf-8") == result.transcript


def test_transcribe_audio_path_falls_back_to_single_speaker(monkeypatch, tmp_path) -> None:
    audio_path = tmp_path / "meeting.wav"
    audio_path.write_bytes(b"fake audio")

    monkeypatch.setitem(__import__("sys").modules, "whisper", FakeWhisperModule)
    monkeypatch.setattr(
        audio,
        "_diarize_speakers",
        lambda path: audio.DiarizationResult(
            turns=[],
            engine="unavailable",
            status="not_configured",
            message="Missing token.",
        ),
    )

    result = audio.transcribe_audio_path(audio_path, output_dir=tmp_path)

    assert result.transcript == (
        "Speaker 1: We agreed to launch.\n"
        "Speaker 1: I will send notes by Friday."
    )
    assert result.diarization_status == "not_configured"
    assert result.diarization_message == "Missing token."


def test_diarization_missing_token_is_actionable(monkeypatch, tmp_path) -> None:
    audio_path = tmp_path / "meeting.wav"
    audio_path.write_bytes(b"fake audio")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)

    result = audio._diarize_speakers(audio_path)

    assert result.status == "not_configured"
    assert "HF_TOKEN" in result.message


def test_diarization_import_error_is_returned(monkeypatch, tmp_path) -> None:
    audio_path = tmp_path / "meeting.wav"
    audio_path.write_bytes(b"fake audio")
    monkeypatch.setenv("HF_TOKEN", "token")
    monkeypatch.setitem(__import__("sys").modules, "pyannote", types.SimpleNamespace())

    result = audio._diarize_speakers(audio_path)

    assert result.status == "dependency_missing"
    assert "pyannote.audio" in result.message


def test_torchaudio_pyannote_compat_adds_missing_metadata(monkeypatch) -> None:
    fake_torchaudio = types.SimpleNamespace()
    monkeypatch.setitem(__import__("sys").modules, "torchaudio", fake_torchaudio)

    audio._ensure_torchaudio_pyannote_compat()

    metadata = fake_torchaudio.AudioMetaData(
        sample_rate=16000,
        num_frames=32000,
        num_channels=1,
        bits_per_sample=16,
        encoding="PCM_S",
    )
    assert metadata.sample_rate == 16000
    assert fake_torchaudio.list_audio_backends() == ["soundfile"]
    assert callable(fake_torchaudio.info)


def test_diarization_itertrack_error_is_returned(monkeypatch, tmp_path) -> None:
    class FakePipeline:
        @staticmethod
        def from_pretrained(model: str, use_auth_token: str):
            return lambda payload: types.SimpleNamespace(
                itertracks=lambda yield_label: (_ for _ in ()).throw(
                    ValueError("bad diarization output")
                )
            )

    audio_path = tmp_path / "meeting.wav"
    audio_path.write_bytes(b"fake audio")
    monkeypatch.setenv("HF_TOKEN", "token")
    monkeypatch.setitem(
        __import__("sys").modules,
        "pyannote.audio",
        types.SimpleNamespace(Pipeline=FakePipeline),
    )
    monkeypatch.setattr(
        audio,
        "_load_audio_for_diarization",
        lambda path: {"waveform": object(), "sample_rate": 16000},
    )

    result = audio._diarize_speakers(audio_path)

    assert result.status == "runtime_failed"
    assert result.message == "bad diarization output"


def test_load_wav_audio_without_ffmpeg(tmp_path) -> None:
    audio_path = tmp_path / "meeting.wav"
    with wave.open(str(audio_path), "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(16000)
        audio_file.writeframes(struct.pack("<hhh", 0, 16384, -16384))

    samples = audio._load_wav_audio_without_ffmpeg(str(audio_path))

    assert samples.dtype.name == "float32"
    assert samples.tolist() == [0.0, 0.5, -0.5]


def test_missing_ffmpeg_non_wav_error_is_actionable(tmp_path) -> None:
    audio_path = tmp_path / "meeting.mp3"
    audio_path.write_bytes(b"fake audio")

    with pytest.raises(RuntimeError, match="requires ffmpeg"):
        audio._load_wav_audio_without_ffmpeg(str(audio_path))
