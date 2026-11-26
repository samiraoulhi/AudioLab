import io
import numpy as np
import soundfile as sf


def read_audio(uploaded_file):

    audio, sr = sf.read(
        io.BytesIO(uploaded_file.getvalue()),
        always_2d=True,
        dtype="float32"
    )

    if audio.size == 0:
        raise ValueError("The audio file is empty.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("The audio contains invalid values.")

    return audio, sr


def convert_to_mono(audio):

    if audio.ndim == 1:
        return audio

    return np.mean(audio, axis=1)


def normalize_audio(audio):

    peak = np.max(np.abs(audio))

    if peak < 1e-12:
        return audio.copy()

    return audio / peak


def create_audio_bytes(audio, sr):

    buffer = io.BytesIO()

    # Normalisation uniquement pour l'écoute/export PCM 16 bits
    audio = normalize_audio(np.asarray(audio))

    sf.write(
        buffer,
        audio,
        sr,
        format="WAV",
        subtype="PCM_16"
    )

    buffer.seek(0)

    return buffer.getvalue()