"""file:// reads one absolute local file."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

from favlo.local_uri import file_uri, materialize, read_file_uri


def test_an_absolute_file_uri_roundtrips(tmp_path: Path) -> None:
    path = tmp_path / "face.png"
    path.write_bytes(b"png")
    uri = file_uri(path)
    assert uri.startswith("file:///")
    assert read_file_uri(uri) == b"png"
    assert materialize(uri) == base64.b64encode(b"png").decode("ascii")
    assert materialize({"uri": uri}) == {"b64_json": materialize(uri)}


def test_a_file_uri_is_a_still(tmp_path: Path) -> None:
    from favlo.mcp_server import _still

    raw = b"\xff" * 8
    path = tmp_path / "face.png"
    path.write_bytes(raw)
    encoded = base64.b64encode(raw).decode("ascii")
    assert encoded.startswith("/")
    assert _still(file_uri(path), {}) == encoded
    assert _still({"type": "image", "data": file_uri(path)}, {}) == encoded
    with pytest.raises(RuntimeError, match="bare path"):
        _still(str(path), {})


def test_a_favlo_uri_is_a_still(tmp_path: Path) -> None:
    from favlo.mcp_server import _still

    raw = b"\xff" * 8
    images = tmp_path / "images"
    videos = tmp_path / "videos"
    images.mkdir()
    videos.mkdir()
    (images / "image_still.png").write_bytes(raw)
    (videos / "video_clip.mp4").write_bytes(b"mp4")
    encoded = base64.b64encode(raw).decode("ascii")
    state = {"image_home": tmp_path}
    assert _still("favlo://images/image_still.png", state) == encoded
    assert _still({"type": "image", "data": "favlo://images/image_still.png"}, state) == encoded
    video = base64.b64encode(b"mp4").decode("ascii")
    assert _still("favlo://videos/video_clip.mp4", state) == video
    with pytest.raises(RuntimeError, match="missing"):
        _still("favlo://images/image_gone.png", state)
    with pytest.raises(RuntimeError, match="bare path"):
        _still(str(images / "image_still.png"), state)


def test_a_plain_filename_is_a_still(tmp_path: Path) -> None:
    from favlo.mcp_server import _still

    raw = b"\xff" * 8
    images = tmp_path / "images"
    videos = tmp_path / "videos"
    images.mkdir()
    videos.mkdir()
    (images / "face.png").write_bytes(raw)
    (videos / "clip.mp4").write_bytes(b"mp4")
    encoded = base64.b64encode(raw).decode("ascii")
    assert _still("face.png", {"image_home": tmp_path}) == encoded
    assert _still("clip.mp4", {"image_home": tmp_path}) == base64.b64encode(b"mp4").decode("ascii")
    with pytest.raises(RuntimeError, match="missing"):
        _still("gone.png", {"image_home": tmp_path})


def test_a_prompt_with_a_slash_is_not_a_still() -> None:
    from favlo.mcp_server import _argument
    from fastmcp.exceptions import ToolError

    prompt = "85mm f/1.8, shallow depth of field"
    assert _argument(prompt, {}) == prompt
    with pytest.raises(ToolError, match="bare path"):
        _argument(str(Path("/tmp/face.png")), {}, still=True)


def test_an_image_list_keeps_each_still(tmp_path: Path) -> None:
    from favlo.mcp_server import _image_list
    from fastmcp.exceptions import ToolError

    raw = b"\xff" * 8
    first = tmp_path / "a.png"
    second = tmp_path / "b.png"
    first.write_bytes(raw)
    second.write_bytes(b"\xfe" * 4)
    encoded = base64.b64encode(raw).decode("ascii")
    other = base64.b64encode(b"\xfe" * 4).decode("ascii")
    assert _image_list([file_uri(first), file_uri(second)], {}) == [encoded, other]
    images = tmp_path / "images"
    images.mkdir()
    (images / "image_still.png").write_bytes(raw)
    mixed = _image_list(
        ["favlo://images/image_still.png", file_uri(second)],
        {"image_home": tmp_path},
    )
    assert mixed == [encoded, other]
    with pytest.raises(ToolError, match="image is required"):
        _image_list([], {})
    with pytest.raises(ToolError, match="bare path"):
        _image_list([str(first)], {})


def test_a_file_uri_still_argument_survives_base64_slashes(tmp_path: Path) -> None:
    from favlo.mcp_server import _argument

    raw = b"\xff" * 8
    path = tmp_path / "face.png"
    path.write_bytes(raw)
    encoded = base64.b64encode(raw).decode("ascii")
    assert "/" in encoded or encoded.startswith("/")
    assert _argument(file_uri(path), {}, still=True) == encoded


def test_mcp_pack_uses_a_favlo_media_uri(tmp_path: Path) -> None:
    from favlo.mcp_server import _mcp_packed

    images = tmp_path / "images"
    audio = tmp_path / "audio"
    images.mkdir()
    audio.mkdir()
    image = images / "image_a.png"
    voice = audio / "voice_smoke.wav"
    image.write_bytes(b"png")
    voice.write_bytes(b"wav")
    packed = _mcp_packed(
        [
            {"metadata": {}, "mediaUri": file_uri(image)},
            {"metadata": {}, "mediaUri": file_uri(voice)},
        ]
    )
    assert packed == [
        {
            "metadata": {},
            "mediaUri": "favlo://images/image_a.png",
            "fileUri": file_uri(image),
        },
        {
            "metadata": {},
            "mediaUri": "favlo://voice/voice_smoke.wav",
            "fileUri": file_uri(voice),
        },
    ]


def test_a_favlo_video_uri_becomes_a_file_uri(tmp_path: Path) -> None:
    from favlo.local_uri import file_uri as local_file_uri
    from favlo.mcp_server import _favlo_file_uri

    videos = tmp_path / "videos"
    videos.mkdir()
    path = videos / "video_clip.mp4"
    path.write_bytes(b"mp4")
    found = _favlo_file_uri("favlo://videos/video_clip.mp4", {"image_home": tmp_path})
    assert found == local_file_uri(path)
    with pytest.raises(RuntimeError, match="missing"):
        _favlo_file_uri("favlo://videos/video_gone.mp4", {"image_home": tmp_path})


def test_a_host_or_a_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="absolute"):
        read_file_uri("file://localhost/tmp/a.png")
    with pytest.raises(ValueError, match="absolute"):
        read_file_uri("file://relative.png")
    missing = file_uri(tmp_path / "gone.png")
    with pytest.raises(ValueError, match="missing"):
        read_file_uri(missing)
