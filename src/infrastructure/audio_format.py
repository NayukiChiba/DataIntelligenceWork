"""识别语音文件的实际容器格式。"""

AUDIO_EXTENSIONS = {".mp3", ".ogg", ".wav", ".opus", ".m4a", ".flac"}


def identify_audio(data: bytes) -> str | None:
    """识别音频文件头并返回实际的扩展名。"""
    if len(data) < 16:
        return None
    if data.startswith(b"OggS"):
        return ".ogg"
    if data.startswith(b"ID3") or (data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
        return ".mp3"
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return ".wav"
    if data.startswith(b"fLaC"):
        return ".flac"
    if data[4:8] == b"ftyp":
        return ".m4a"
    return None
