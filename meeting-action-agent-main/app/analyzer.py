"""Meeting transcript analysis helpers for the local UI."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types

from app.schemas import ActionItem, MeetingActionOutput

load_dotenv()


@dataclass(frozen=True)
class AnalysisResult:
    output: MeetingActionOutput
    engine: str
    fallback_reason: str | None = None


def normalize_transcript(raw_text: str) -> str:
    """Convert plain text or QMSum-style JSON into speaker transcript text."""
    text = raw_text.strip()
    if not text:
        return ""

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        try:
            payload = json.loads("{" + text + "}")
        except json.JSONDecodeError:
            return text

    if isinstance(payload, dict) and isinstance(payload.get("meeting_transcripts"), list):
        lines: list[str] = []
        for turn in payload["meeting_transcripts"]:
            if not isinstance(turn, dict):
                continue
            speaker = str(turn.get("speaker") or "Speaker").strip()
            content = str(turn.get("content") or "").strip()
            if content:
                lines.append(f"{speaker}: {content}")
        return "\n".join(lines)

    if isinstance(payload, dict) and isinstance(payload.get("transcript"), str):
        return payload["transcript"].strip()

    return text


def analyze_meeting(raw_text: str) -> MeetingActionOutput:
    """Analyze a meeting transcript with Gemini, falling back to safe heuristics."""
    return analyze_meeting_with_metadata(raw_text).output


def analyze_meeting_with_metadata(raw_text: str) -> AnalysisResult:
    """Analyze a meeting transcript and report which engine was used."""
    transcript = normalize_transcript(raw_text)
    if not transcript:
        return AnalysisResult(
            output=MeetingActionOutput(
                meeting_type="Unknown",
                follow_up_email="No transcript text was provided.",
            ),
            engine="local_fallback",
            fallback_reason="No transcript text was provided.",
        )

    if _google_model_is_configured():
        try:
            return AnalysisResult(output=_analyze_with_google(transcript), engine=_google_engine_name())
        except Exception as exc:
            return AnalysisResult(
                output=_heuristic_analysis(transcript),
                engine="local_fallback",
                fallback_reason=f"Gemini call failed: {exc}",
            )

    return AnalysisResult(
        output=_heuristic_analysis(transcript),
        engine="local_fallback",
        fallback_reason=(
            "Google credentials are not configured. For Vertex AI set "
            "GOOGLE_CLOUD_PROJECT and authenticate with gcloud."
        ),
    )


def _google_model_is_configured() -> bool:
    use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "true").lower() == "true"
    if use_vertex:
        return bool(os.getenv("GOOGLE_CLOUD_PROJECT"))
    return bool(os.getenv("GOOGLE_API_KEY"))


def _google_engine_name() -> str:
    use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "true").lower() == "true"
    return "gemini_vertex_ai" if use_vertex else "gemini_api_key"


def _analyze_with_google(transcript: str) -> MeetingActionOutput:
    model = os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")
    use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "true").lower() == "true"
    client = genai.Client(
        vertexai=use_vertex,
        project=os.getenv("GOOGLE_CLOUD_PROJECT") if use_vertex else None,
        location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1") if use_vertex else None,
        api_key=os.getenv("GOOGLE_API_KEY") if not use_vertex else None,
    )
    prompt = (
        "Extract meeting-to-action outputs as JSON. Do not guess owners; use "
        "Unassigned when no explicit owner is stated. Do not guess deadlines; "
        "use Unknown when no explicit deadline is stated. Return keys: "
        "meeting_type, decisions, action_items, open_questions, follow_up_email. "
        "action_items must contain owner, task, deadline, status.\n\n"
        f"Transcript:\n{transcript}"
    )
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    payload: dict[str, Any] = json.loads(response.text or "{}")
    return MeetingActionOutput.model_validate(payload)


def _heuristic_analysis(transcript: str) -> MeetingActionOutput:
    lines = [line.strip() for line in transcript.splitlines() if line.strip()]
    decisions: list[str] = []
    questions: list[str] = []
    action_items: list[ActionItem] = []

    for line in lines:
        speaker, content = _split_speaker(line)
        lowered = content.lower()
        if content.endswith("?"):
            questions.append(content)
            continue
        if "decide" in lowered or "decision" in lowered or "agreed" in lowered:
            decisions.append(_clean_sentence(content))
        task = _extract_task(content)
        if task:
            action_items.append(
                ActionItem(
                    owner=speaker if _has_explicit_owner(content) else "Unassigned",
                    task=task,
                    deadline=_extract_deadline(content),
                )
            )

    follow_up_email = _build_follow_up_email(decisions, action_items, questions)
    return MeetingActionOutput(
        meeting_type=_guess_meeting_type(transcript),
        decisions=decisions,
        action_items=action_items,
        open_questions=questions,
        follow_up_email=follow_up_email,
    )


def _split_speaker(line: str) -> tuple[str, str]:
    if ":" not in line:
        return "Unassigned", line
    speaker, content = line.split(":", 1)
    return speaker.strip() or "Unassigned", content.strip()


def _clean_sentence(content: str) -> str:
    content = re.sub(r"\s+", " ", content).strip()
    return content if content.endswith(".") else f"{content}."


def _extract_task(content: str) -> str | None:
    patterns = [
        r"\bI will\s+(?P<task>.+)",
        r"\bI'll\s+(?P<task>.+)",
        r"\bI can\s+(?P<task>.+)",
        r"\b(?P<task>.+?)\s+needs to be done",
        r"\bwe need to\s+(?P<task>.+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, content, flags=re.IGNORECASE)
        if match:
            task = match.group("task")
            task = re.sub(r"\s+by\s+.+$", "", task, flags=re.IGNORECASE)
            return _clean_sentence(task).rstrip(".")
    return None


def _has_explicit_owner(content: str) -> bool:
    return bool(re.search(r"\b(I will|I'll|I can)\b", content, flags=re.IGNORECASE))


def _extract_deadline(content: str) -> str:
    match = re.search(
        r"\bby\s+([A-Z]?[a-z]+(?:day)?|tomorrow|today|next week|Friday|Thursday|Monday)\b",
        content,
        flags=re.IGNORECASE,
    )
    if not match:
        return "Unknown"
    return match.group(1).strip()


def _guess_meeting_type(transcript: str) -> str:
    lowered = transcript.lower()
    if "product" in lowered or "demo" in lowered or "launch" in lowered:
        return "Product Planning"
    if "research" in lowered or "paper" in lowered:
        return "Research Meeting"
    return "Unknown"


def _build_follow_up_email(
    decisions: list[str], action_items: list[ActionItem], questions: list[str]
) -> str:
    lines = ["Subject: Meeting follow-up", "", "Hi team,", ""]
    if decisions:
        lines.append("Decisions made:")
        lines.extend(f"- {decision}" for decision in decisions)
        lines.append("")
    if action_items:
        lines.append("Action items:")
        lines.extend(
            f"- {item.owner}: {item.task} (Due {item.deadline})"
            for item in action_items
        )
        lines.append("")
    if questions:
        lines.append("Open questions:")
        lines.extend(f"- {question}" for question in questions)
        lines.append("")
    if not decisions and not action_items and not questions:
        lines.append("No clear decisions, action items, or unresolved questions were found.")
        lines.append("")
    lines.extend(["Best,", "Meeting-to-Action Agent"])
    return "\n".join(lines)
