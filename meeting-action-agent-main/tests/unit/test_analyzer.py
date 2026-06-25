from app.analyzer import analyze_meeting, analyze_meeting_with_metadata, normalize_transcript


def test_normalize_qmsum_fragment_without_outer_braces() -> None:
    raw = '"meeting_transcripts": [{"speaker": "Grad C", "content": "Nice ."}]'

    assert normalize_transcript(raw) == "Grad C: Nice ."


def test_analyze_chatter_returns_empty_structured_sections(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    output = analyze_meeting(
        '"meeting_transcripts": ['
        '{"speaker": "Grad D", "content": "Is that good ?"},'
        '{"speaker": "Grad C", "content": "Right ."}'
        "]"
    )

    assert output.decisions == []
    assert output.action_items == []
    assert output.open_questions == ["Is that good ?"]


def test_analysis_metadata_reports_fallback_without_google_credentials(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    result = analyze_meeting_with_metadata("Grad A: Is that good?")

    assert result.engine == "local_fallback"
    assert result.fallback_reason
