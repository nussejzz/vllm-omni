# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Client contract for the opt-in MAGI-2 continuation workflow."""

import json

import pytest

from tools.magi2 import long_video
from vllm_omni.diffusion.models.magi2.window import Window

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def test_submit_chain_and_resume_verified_windows(tmp_path, mocker):
    http = mocker.patch.object(long_video.requests, "Session").return_value.__enter__.return_value
    mocker.patch.object(long_video, "_validate")
    prompts = []
    jobs = []
    downloads = []
    for i in range(3):
        path = tmp_path / f"{i}.md"
        path.write_text(f"scene {i}")
        prompts.append(path)
        submitted = mocker.Mock()
        submitted.json.return_value = {"id": f"window{i}"}
        jobs.append(submitted)
        complete = mocker.Mock()
        complete.json.return_value = {"status": "completed", "remixed_from_video_id": f"window{i - 1}" if i else None}
        content = mocker.MagicMock()
        content.__enter__.return_value.iter_content.return_value = [f"video-{i}".encode()]
        downloads.extend([complete, content])
    http.post.side_effect = jobs
    http.get.side_effect = downloads
    args = ("http://localhost:8000", prompts, tmp_path, Window(750), 30, "1472x640", 42)
    clips = long_video.generate(*args)
    assert [f.read_bytes() for f in clips] == [b"video-0", b"video-1", b"video-2"]
    assert long_video.generate(*args) == clips
    assert http.post.call_count == 3 and http.get.call_count == 6
    for i, call in enumerate(http.post.call_args_list):
        fields = {k: v for k, (_, v) in call.kwargs["files"]}
        assert fields["prompt"] == f"scene {i}"
        assert fields["seed"] == str(42 + 10007 * i)
        assert fields["seconds"] == "30" and fields["fps"] == "25" and fields["num_inference_steps"] == "16"
        extra = json.loads(fields["extra_params"])
        assert extra["continuation_lookahead_frames"] == 25 and extra["continue_overlap_frames"] == 33
        assert not {"reference_groups", "latent_cache_key", "continue_into"} & extra.keys()
        if i:
            assert extra["continue_from"] == f"window{i - 1}"
            assert extra["continuation_pin"] == "all" and extra["continuation_clock"] == "window"
            assert extra["overlap_duration"] == 1.32 and extra["continue_return_overlap"] is True
        else:
            assert "continue_from" not in extra
    clips[1].write_bytes(b"changed")
    with pytest.raises(ValueError, match="receipt"):
        long_video.generate(*args)
    prompts[0].write_text("new text")
    with pytest.raises(ValueError, match="Inputs changed"):
        long_video.generate(*args)
    assert http.post.call_count == 3


def test_splice_applies_sample_phase_and_crossfade_only_to_audio():
    graph = long_video.filters(Window(750), 3)
    assert "[0:v]trim=start_frame=0:end_frame=708," in graph
    assert "[1:v]trim=start_frame=16:end_frame=708," in graph
    assert "[2:v]trim=start_frame=16:end_frame=725," in graph
    assert f"[0:a]atrim=start_sample=0:end_sample={708 * 1764 + 662}," in graph
    assert f"[1:a]atrim=start_sample={16 * 1764 + 80}:end_sample={708 * 1764 + 80 + 662}," in graph
    assert f"[2:a]atrim=start_sample={16 * 1764 + 160}:end_sample={725 * 1764 + 160}," in graph
    assert graph.count("acrossfade=ns=662") == 2
    assert graph.count("concat=n=3:v=1:a=0") == 1
    with pytest.raises(ValueError, match="at least two"):
        long_video.filters(Window(750), 1)
