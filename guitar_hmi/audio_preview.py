"""Short mono preview playback with a position tied to the audio output clock."""
from collections import deque
import math

import numpy as np
import sounddevice as sd


class AudioPreview:
    def __init__(self, audio, sr, speed=1.):
        self.audio, self.sr = audio, sr
        self.speed = float(speed)
        if not .25 <= self.speed <= 2.:
            raise ValueError("Preview speed must be between quarter and double speed")
        self._output_samples = math.ceil(len(audio) / self.speed)
        self.stream = None
        self.finished = False
        self._queued = 0
        self._segments = deque(maxlen=256)

    def start(self):
        try:
            self.stream = sd.OutputStream(samplerate=self.sr, channels=1,
                dtype="float32", callback=self._callback, finished_callback=self._finished)
            self.stream.start()
        except (OSError, RuntimeError, sd.PortAudioError) as exc:
            self.close()
            raise RuntimeError(str(exc)) from exc

    def _callback(self, output, frames, timing, status):
        # Only audio/state work here. Qt reads the clock anchor on its own timer.
        output.fill(0)
        count = min(frames, self._output_samples - self._queued)
        if self.speed == 1.:
            output[:count, 0] = self.audio[self._queued:self._queued + count]
        else:
            # Interpolate only this output block. No full-take slow buffer or
            # unsupported device sample rate is needed for tape-style playback.
            positions = (self._queued + np.arange(count)) * self.speed
            left = positions.astype(np.int64)
            right = np.minimum(left + 1, len(self.audio) - 1)
            fraction = positions - left
            output[:count, 0] = self.audio[left] * (1-fraction) + self.audio[right] * fraction
        self._segments.append((self._queued, count, timing.outputBufferDacTime))
        self._queued += count
        if self._queued >= self._output_samples:
            raise sd.CallbackStop

    def _finished(self):
        self.finished = True

    def position_samples(self):
        if self.finished:
            return len(self.audio)
        if not self._segments:
            return 0
        try:
            now = self.stream.time
        except (OSError, RuntimeError, sd.PortAudioError) as exc:
            raise RuntimeError(str(exc)) from exc
        while len(self._segments) > 1 and self._segments[1][2] <= now:
            self._segments.popleft()
        offset, count, dac_time = self._segments[0]
        heard = offset + max(0, min(count, round((now - dac_time) * self.sr)))
        return min(len(self.audio), round(heard * self.speed))

    def close(self):
        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                stream.abort()
            except (OSError, RuntimeError, sd.PortAudioError):
                pass
            finally:
                try:
                    stream.close()
                except (OSError, RuntimeError, sd.PortAudioError):
                    pass
