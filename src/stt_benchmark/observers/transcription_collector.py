"""Observer for collecting transcription results from Pipecat pipeline."""

import asyncio

from loguru import logger
from pipecat.frames.frames import TranscriptionFrame, VADUserStoppedSpeakingFrame
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.services.stt_service import STTService


class TranscriptionCollectorObserver(BaseObserver):
    """Observer that captures final transcription results from STT services.

    Collects TranscriptionFrames (final results only) and concatenates them
    to build the complete transcription for WER calculation.

    It also records the timing needed for TTFS (Time To Final Sentence): the
    end-of-turn latency from when the user stops speaking to the last final
    transcript segment. Both the VAD stop event and the transcript frames carry
    ``FramePushed.timestamp`` (monotonic nanoseconds on the pipeline clock), so
    the interval is measured in a single consistent clock. The anchor matches
    Pipecat's TTFB reference (the VAD stop event minus its ``stop_secs``), which
    keeps ``TTFS >= TTFB``.
    """

    def __init__(self):
        super().__init__()
        # Final transcriptions keyed by sample ID (concatenated)
        self.transcriptions: dict[str, str] = {}

        # TTFS timing keyed by sample ID (pipeline-clock nanoseconds).
        # _vad_stop_ns: timestamp of the last VADUserStoppedSpeakingFrame.
        # _vad_stop_secs: the stop_secs that frame carried (anchor correction).
        # _last_transcript_ns: timestamp of the last TranscriptionFrame.
        self._vad_stop_ns: dict[str, int] = {}
        self._vad_stop_secs: dict[str, float] = {}
        self._last_transcript_ns: dict[str, int] = {}

        # Current sample being processed
        self._current_sample_id: str | None = None

        # Event signaling that a final transcription was received
        self._transcription_received = asyncio.Event()

    def _reset_timing(self, sample_id: str) -> None:
        """Drop any TTFS timing state for a sample (fresh start)."""
        self._vad_stop_ns.pop(sample_id, None)
        self._vad_stop_secs.pop(sample_id, None)
        self._last_transcript_ns.pop(sample_id, None)

    def set_current_sample(self, sample_id: str) -> None:
        """Set the current sample being processed.

        Args:
            sample_id: The ID of the audio sample being processed.
        """
        self._current_sample_id = sample_id
        self._transcription_received.clear()
        # Clear any previous transcription for this sample (fresh start)
        if sample_id in self.transcriptions:
            del self.transcriptions[sample_id]
        self._reset_timing(sample_id)

    def reset(self) -> None:
        """Reset the observer state for a new sample."""
        self._current_sample_id = None
        self._transcription_received.clear()

    async def on_push_frame(self, data: FramePushed) -> None:
        """Handle frame push events, capturing transcript and VAD-stop timing.

        Args:
            data: Frame push event data containing source, frame, and timestamp.
        """
        frame = data.frame

        # Capture the end-of-speech anchor for TTFS. This frame originates from
        # the VAD processor (not the STT service), so it is handled before the
        # STTService source filter below. Overwriting keeps the last stop event.
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._current_sample_id:
                self._vad_stop_ns[self._current_sample_id] = data.timestamp
                self._vad_stop_secs[self._current_sample_id] = frame.stop_secs
            return

        # Only capture frames originating from the STT service
        if not isinstance(data.source, STTService):
            return

        if isinstance(frame, TranscriptionFrame):
            if self._current_sample_id:
                self._last_transcript_ns[self._current_sample_id] = data.timestamp
            self._handle_transcription(frame.text)

    def _handle_transcription(self, text: str) -> None:
        """Handle a final transcription result by concatenating.

        Args:
            text: The transcription text segment.
        """
        if not self._current_sample_id:
            logger.warning("Received transcription but no current sample set")
            return

        # Concatenate final transcriptions (streaming STT sends multiple segments)
        if self._current_sample_id in self.transcriptions:
            self.transcriptions[self._current_sample_id] += " " + text
        else:
            self.transcriptions[self._current_sample_id] = text

        logger.debug(
            f"Transcription for {self._current_sample_id}: "
            f"'{text}' (total: {len(self.transcriptions[self._current_sample_id])} chars)"
        )

        # Signal that transcription was received
        self._transcription_received.set()

    async def wait_for_transcription(self, timeout: float = 30.0) -> str | None:
        """Wait for a final transcription to be received.

        Args:
            timeout: Maximum time to wait in seconds.

        Returns:
            The full concatenated transcription text, or None if timeout.
        """
        try:
            await asyncio.wait_for(self._transcription_received.wait(), timeout)
            return self.transcriptions.get(self._current_sample_id)
        except asyncio.TimeoutError:
            logger.warning(f"Timeout waiting for transcription after {timeout}s")
            return None

    def get_transcription_for_sample(self, sample_id: str) -> str | None:
        """Get the full transcription for a specific sample.

        Args:
            sample_id: The sample ID to look up.

        Returns:
            The full concatenated transcription text, or None if not found.
        """
        return self.transcriptions.get(sample_id)

    def get_ttfs_for_sample(self, sample_id: str) -> float | None:
        """Compute TTFS (end-of-turn latency) for a sample, in seconds.

        TTFS is the interval from when the user stopped speaking to the last
        final transcript segment::

            ttfs = (last_transcript_ns - vad_stop_ns) / 1e9 + vad_stop_secs

        The ``+ vad_stop_secs`` shifts the anchor to the true speech end (the VAD
        needs ``stop_secs`` of silence to confirm the stop), matching Pipecat's
        TTFB reference.

        Args:
            sample_id: The sample ID to look up.

        Returns:
            TTFS in seconds, or None if the VAD stop or transcript timing is
            missing, or if no transcript arrived after the last VAD stop.
        """
        vad_stop_ns = self._vad_stop_ns.get(sample_id)
        last_transcript_ns = self._last_transcript_ns.get(sample_id)
        if vad_stop_ns is None or last_transcript_ns is None:
            return None
        if last_transcript_ns < vad_stop_ns:
            # Last transcript predates the final VAD stop — no end-of-turn
            # segment to measure against.
            return None
        stop_secs = self._vad_stop_secs.get(sample_id, 0.0)
        return (last_transcript_ns - vad_stop_ns) / 1e9 + stop_secs

    def clear(self) -> None:
        """Clear all collected transcriptions."""
        self.transcriptions.clear()
        self._vad_stop_ns.clear()
        self._vad_stop_secs.clear()
        self._last_transcript_ns.clear()
        self._current_sample_id = None
        self._transcription_received.clear()
