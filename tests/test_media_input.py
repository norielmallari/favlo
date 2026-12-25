"""Chat media parts resolve through the shared loader."""

import base64
from pathlib import Path

import pytest

from favlo.images import store_image
from favlo.media_input import image_bytes, stored_bytes, video_bytes
from favlo.videos import store_video
from favlo.voice import voice_dir

_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf"
    b"\xc0\x00\x00\x00\x03\x00\x01\x00\x05\xfe\xd4\xef\x00\x00\x00\x00IEND\xaeB`\x82"
)


def test_a_stored_image_uri_reads_the_png(tmp_path: Path) -> None:
    store_image("image_still", _PNG, home=tmp_path)
    part = {"type": "image_url", "image_url": {"url": "favlo://images/image_still.png"}}
    assert image_bytes(part, home=tmp_path) == _PNG
    bare = {"image_url": "favlo://images/image_still"}
    assert image_bytes(bare, home=tmp_path) == _PNG


def test_a_data_url_and_raw_base64_still_decode() -> None:
    encoded = base64.b64encode(_PNG).decode()
    data = {"image_url": {"url": "data:image/png;base64," + encoded}}
    assert image_bytes(data) == _PNG
    assert image_bytes({"image_url": encoded}) == _PNG


def test_file_and_loopback_urls_are_refused() -> None:
    with pytest.raises(RuntimeError, match="http or https"):
        image_bytes({"image_url": {"url": "file:///still.png"}})
    with pytest.raises(RuntimeError, match="public address"):
        image_bytes({"image_url": {"url": "http://127.0.0.1/still.png"}})


def test_a_video_uri_on_an_image_part_is_refused(tmp_path: Path) -> None:
    store_video("video_clip", b"mp4-bytes", home=tmp_path)
    with pytest.raises(RuntimeError, match="not a stored image"):
        image_bytes({"image_url": "favlo://videos/video_clip.mp4"}, home=tmp_path)
    part = {"video_url": "favlo://videos/video_clip.mp4"}
    assert video_bytes(part, home=tmp_path) == b"mp4-bytes"


def test_a_missing_or_unsafe_stored_image_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="missing"):
        image_bytes({"image_url": "favlo://images/image_gone.png"}, home=tmp_path)
    with pytest.raises(RuntimeError, match="not a stored media file"):
        image_bytes({"image_url": "favlo://images/../secret.png"}, home=tmp_path)


def test_voice_and_music_uris_are_readable(tmp_path: Path) -> None:
    folder = voice_dir(tmp_path)
    folder.mkdir(parents=True)
    (folder / "voice_line.wav").write_bytes(b"RIFF-voice")
    (folder / "music_bed.wav").write_bytes(b"RIFF-music")
    assert stored_bytes("favlo://voice/voice_line.wav", home=tmp_path) == b"RIFF-voice"
    assert stored_bytes("favlo://music/music_bed.wav", home=tmp_path) == b"RIFF-music"
    with pytest.raises(RuntimeError, match="not a stored image"):
        stored_bytes("favlo://voice/voice_line.wav", expect="images", home=tmp_path)
