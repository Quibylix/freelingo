import hashlib
import json
import math
import time

import httpx
import openai

from app.core.app_logger import get_logger
from app.schemas.tts_stt import CLOUD_TTS_VOICES
from app.services.gemini_tts_service import GeminiTTSService
from app.services.openai_realtime_tts import synthesize_realtime
from app.services.prompts.speech import build_realtime_reading_instructions

logger = get_logger(__name__)

_OPENAI_REALTIME_VOICES = frozenset(
    {"alloy", "ash", "ballad", "cedar", "coral", "echo", "marin", "sage", "shimmer", "verse"}
)


_OPENAI_COMPATIBLE_FORMATS = {
    "wav": ("wav", "audio/wav"),
    "mp3": ("mp3", "audio/mpeg"),
}


def get_tts_audio_format(service: object) -> tuple[str, str]:
    """Return the file extension and MIME type of the selected adapter's output."""
    if isinstance(service, OpenAICompatibleTTSService):
        return service.audio_format
    if isinstance(service, (GeminiTTSService, OpenAITTSService)):
        return "wav", "audio/wav"
    return "mp3", "audio/mpeg"


class KokoroTTSService:
    def __init__(self, base_url: str, voice: str) -> None:
        self.base_url = base_url
        self.voice = voice

    async def health(self) -> None:
        """Raise if Kokoro is unreachable."""
        async with httpx.AsyncClient() as client:
            r = await client.get(f"{self.base_url}/v1/models", timeout=5.0)
            r.raise_for_status()

    async def synthesize(
        self, text: str, voice: str | None = None, language: str | None = None
    ) -> bytes:
        """Call Kokoro-FastAPI and return MP3 audio bytes."""
        _ = language  # Kokoro handles language via the voice model itself
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/v1/audio/speech",
                json={
                    "model": "kokoro",
                    "input": text,
                    "voice": voice or self.voice,
                    "response_format": "mp3",
                },
                timeout=30.0,
            )
            response.raise_for_status()
            return response.content


class OpenAITTSService:
    def __init__(
        self,
        api_key: str,
        model: str,
        voice: str,
        speed: float = 1.0,
        timeout: float | None = None,
        *,
        female_voice: str = "marin",
        male_voice: str = "cedar",
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("TTS_PROVIDER=openai requires OPENAI_TTS_MODEL to be set")
        self.model = model.strip()
        if not isinstance(voice, str) or voice not in CLOUD_TTS_VOICES:
            raise ValueError("OpenAI TTS voice must be female or male")
        if (
            isinstance(speed, bool)
            or not isinstance(speed, (float, int))
            or not 0.25 <= speed <= 1.5
        ):
            raise ValueError("OpenAI TTS Realtime speed must be between 0.25 and 1.5")
        for name, value in (("female_voice", female_voice), ("male_voice", male_voice)):
            if not isinstance(value, str) or value.strip() not in _OPENAI_REALTIME_VOICES:
                raise ValueError(f"OpenAI TTS {name} is not supported by {self.model}")
        self._client = openai.AsyncOpenAI(api_key=api_key)
        self.voice = voice
        self.female_voice = female_voice.strip()
        self.male_voice = male_voice.strip()
        self.speed = speed
        self.timeout = timeout

    def _resolve_voice(self, voice: str | None) -> str:
        selected = self.voice if voice is None else voice
        if not isinstance(selected, str) or selected not in CLOUD_TTS_VOICES:
            raise ValueError("OpenAI TTS voice must be female or male")
        return self.female_voice if selected == "female" else self.male_voice

    async def health(self) -> None:
        """Raise if OpenAI TTS is unreachable (lightweight models list call)."""
        await self._client.models.list()

    def get_cache_key(
        self, text: str, voice: str | None = None, language: str | None = None
    ) -> str:
        identity = {
            "text": text,
            "locale": language,
            "provider": "openai",
            "model": self.model,
            "voice": self._resolve_voice(voice),
            "speed": self.speed,
            "format": get_tts_audio_format(self)[0],
            "instructions": build_realtime_reading_instructions(text.strip(), language),
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    async def synthesize(
        self, text: str, voice: str | None = None, language: str | None = None
    ) -> bytes:
        """Read the supplied script over Realtime and return complete WAV audio."""
        text = text.strip()
        if not text:
            logger.warning("[tts-openai] Empty text received for synthesis")
            return b""

        req_voice = self._resolve_voice(voice)
        input_len = len(text)
        start_t = time.perf_counter()
        logger.info(
            "[tts-openai] request_start model=%s voice=%s chars=%d",
            self.model,
            req_voice,
            input_len,
        )
        audio, request_id = await synthesize_realtime(
            client=self._client,
            model=self.model,
            voice=req_voice,
            speed=self.speed,
            instructions=build_realtime_reading_instructions(text, language),
            timeout=self.timeout,
        )
        elapsed_ms = (time.perf_counter() - start_t) * 1000
        logger.info(
            "[tts-openai] request_ok model=%s voice=%s chars=%d bytes=%d ms=%.1f request_id=%s",
            self.model,
            req_voice,
            input_len,
            len(audio),
            round(elapsed_ms, 1),
            request_id,
        )
        return audio


class OpenAICompatibleTTSService:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        voice: str = "female",
        female_voice: str = "",
        male_voice: str = "",
        speed: float = 1.0,
        response_format: str = "wav",
        api_key: str = "",
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError(
                "TTS_PROVIDER=openai_compatible requires OPENAI_COMPATIBLE_TTS_BASE_URL to be set"
            )
        base_url = base_url.strip().rstrip("/")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("OPENAI_COMPATIBLE_TTS_BASE_URL must start with http:// or https://")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(
                "TTS_PROVIDER=openai_compatible requires OPENAI_COMPATIBLE_TTS_MODEL to be set"
            )
        if voice not in CLOUD_TTS_VOICES:
            raise ValueError("OpenAI-compatible TTS voice must be female or male")
        for label, value in (("FEMALE", female_voice), ("MALE", male_voice)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"TTS_PROVIDER=openai_compatible requires "
                    f"OPENAI_COMPATIBLE_TTS_{label}_VOICE to be set"
                )
        if (
            isinstance(speed, bool)
            or not isinstance(speed, (int, float))
            or not math.isfinite(speed)
            or speed <= 0
        ):
            raise ValueError("OPENAI_COMPATIBLE_TTS_SPEED must be a positive finite number")
        if response_format not in _OPENAI_COMPATIBLE_FORMATS:
            raise ValueError("OPENAI_COMPATIBLE_TTS_RESPONSE_FORMAT must be wav or mp3")
        self.base_url = base_url
        self.api_key = api_key.strip() if isinstance(api_key, str) else ""
        self.model = model.strip()
        self.voice = voice
        self.female_voice = female_voice.strip()
        self.male_voice = male_voice.strip()
        self.speed = float(speed)
        self.response_format = response_format

    @property
    def audio_format(self) -> tuple[str, str]:
        return _OPENAI_COMPATIBLE_FORMATS[self.response_format]

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _resolve_voice(self, voice: str | None) -> str:
        selected = self.voice if voice is None else voice
        if not isinstance(selected, str) or selected not in CLOUD_TTS_VOICES:
            raise ValueError("OpenAI-compatible TTS voice must be female or male")
        return self.female_voice if selected == "female" else self.male_voice

    def get_cache_key(
        self, text: str, voice: str | None = None, language: str | None = None
    ) -> str:
        identity = {
            "text": text,
            "locale": language,
            "provider": "openai_compatible",
            "base_url": self.base_url,
            "model": self.model,
            "voice": self._resolve_voice(voice),
            "speed": self.speed,
            "format": self.response_format,
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    async def health(self) -> None:
        """Raise if the OpenAI-compatible TTS service is unreachable."""
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{self.base_url}/models",
                headers=self._headers(),
                timeout=5.0,
            )
            response.raise_for_status()

    async def synthesize(
        self, text: str, voice: str | None = None, language: str | None = None
    ) -> bytes:
        """Synthesize speech through the standard OpenAI-compatible audio endpoint."""
        _ = language
        text = text.strip()
        if not text:
            logger.warning("[tts-openai-compatible] Empty text received for synthesis")
            return b""
        payload = {
            "model": self.model,
            "input": text,
            "voice": self._resolve_voice(voice),
            "speed": self.speed,
            "response_format": self.response_format,
        }
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/audio/speech",
                json=payload,
                headers=self._headers(),
                timeout=60.0,
            )
            response.raise_for_status()
            return response.content
