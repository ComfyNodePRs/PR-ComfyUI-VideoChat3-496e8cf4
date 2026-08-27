from __future__ import annotations

import hashlib
import io as python_io
import json
import os
import re
import tempfile
from pathlib import Path

import comfy.model_management as model_management
import folder_paths
from comfy_api.latest import ComfyAPISync, Input, io, ui

from .engine import MODEL_ID, MODEL_REVISION, VideoChat3RuntimeOptions, analyze_video


MODEL_FOLDER = "videochat3"
HF_MODEL_CHOICE = f"hf://{MODEL_ID}"
DEFAULT_MODEL_DIRECTORY = Path(folder_paths.models_dir) / MODEL_FOLDER
DEFAULT_MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
folder_paths.add_model_folder_path(MODEL_FOLDER, str(DEFAULT_MODEL_DIRECTORY), is_default=True)


def registered_model_roots() -> list[Path]:
    return [Path(path).expanduser().resolve() for path in folder_paths.get_folder_paths(MODEL_FOLDER)]


def model_choices() -> list[str]:
    choices = [HF_MODEL_CHOICE]
    seen: set[Path] = set()
    for root in registered_model_roots():
        if not root.is_dir():
            continue
        configs = [root / "config.json"] if (root / "config.json").is_file() else []
        configs.extend(root.rglob("config.json"))
        for config_path in configs:
            model_path = config_path.parent.resolve()
            if model_path in seen:
                continue
            seen.add(model_path)
            choices.append(f"local://{model_path.as_posix()}")
    return choices


def resolve_model_source(model: str, model_path: str) -> tuple[str, bool]:
    override = model_path.strip()
    selected = override or model
    if selected.startswith("hf://"):
        repo_id = selected.removeprefix("hf://")
        if repo_id != MODEL_ID:
            raise ValueError(f"Unsupported Hugging Face model: {repo_id}")
        return repo_id, False

    from_registered_choice = selected.startswith("local://")
    raw_path = selected.removeprefix("local://")
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        if ".." in candidate.parts:
            raise ValueError("Relative model_path cannot contain '..'")
        matches = [(root / candidate).resolve() for root in registered_model_roots() if (root / candidate).is_dir()]
        if not matches:
            raise FileNotFoundError(f"VideoChat3 model folder was not found in registered model paths: {raw_path}")
        candidate = matches[0]
    else:
        candidate = candidate.resolve()

    if from_registered_choice and not any(candidate.is_relative_to(root) for root in registered_model_roots()):
        raise ValueError("Selected model is outside the registered videochat3 model paths")
    if not candidate.is_dir() or not (candidate / "config.json").is_file():
        raise FileNotFoundError(f"VideoChat3 model folder must contain config.json: {candidate}")
    return str(candidate), True


def validate_output_prefix(output_prefix: str) -> str | None:
    relative = Path(output_prefix.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts or not relative.name:
        return "output_prefix must be a relative path inside the ComfyUI output directory"
    return None


def checkpoint_path(output_prefix: str, identity: dict, options: dict) -> Path:
    error = validate_output_prefix(output_prefix)
    if error:
        raise ValueError(error)
    output_root = Path(folder_paths.get_output_directory()).resolve()
    relative = Path(output_prefix.replace("\\", "/"))
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", relative.name).strip("._") or "analysis"
    digest = hashlib.sha256(json.dumps({"source": identity, "options": options}, sort_keys=True).encode()).hexdigest()[:16]
    directory = (output_root / relative.parent).resolve()
    if os.path.commonpath((str(output_root), str(directory))) != str(output_root):
        raise ValueError("output_prefix escapes the ComfyUI output directory")
    return directory / f"{stem}_{digest}.json"


def materialize_video(video: Input.Video) -> tuple[Path, float, float, dict, Path | None]:
    source_start, _ = video.get_active_trim_window()
    duration = float(video.get_duration())
    if duration <= 0:
        raise ValueError("Video duration must be positive")
    source = video.get_stream_source()
    if isinstance(source, (str, os.PathLike)):
        video_path = Path(source).resolve()
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        stat = video_path.stat()
        identity = {"path": str(video_path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        return video_path, float(source_start), duration, identity, None
    if not isinstance(source, python_io.BytesIO):
        raise TypeError(f"Unsupported ComfyUI video source: {type(source).__name__}")

    source.seek(0)
    handle, temporary_name = tempfile.mkstemp(suffix=".mp4", dir=folder_paths.get_temp_directory())
    os.close(handle)
    temporary_path = Path(temporary_name)
    digest = hashlib.sha256()
    size = 0
    with temporary_path.open("wb") as output:
        while chunk := source.read(1024 * 1024):
            output.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    source.seek(0)
    identity = {"sha256": digest.hexdigest(), "size": size}
    return temporary_path, float(source_start), duration, identity, temporary_path


class VideoChat3Understand(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VideoChat3LongVideoUnderstand",
            display_name="Video Chat 3",
            category="video/understanding",
            description="Analyze sampled visual frames with VideoChat3-4B. Model path, precision, download, and attention settings are configured directly on this node. Audio is not transcribed. GPU memory is released after execution.",
            search_aliases=["video chat", "video summary", "video understanding", "VideoChat3"],
            is_output_node=True,
            not_idempotent=True,
            inputs=[
                io.Video.Input("video", tooltip="Connect ComfyUI Load Video or another VIDEO-producing node."),
                io.Combo.Input(
                    "model",
                    options=model_choices(),
                    default=HF_MODEL_CHOICE,
                    tooltip="Hugging Face cache or a model discovered in ComfyUI's registered videochat3 paths.",
                ),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="Create a timestamped summary and identify important visible events.",
                    tooltip="Question or analysis goal. VideoChat3 analyzes visuals only, not audio.",
                ),
                io.Float.Input("chunk_seconds", default=120.0, min=10.0, max=3600.0, step=10.0),
                io.Int.Input("nframes", default=8, min=2, max=64, step=2),
                io.Int.Input("max_pixels", default=100352, min=100352, max=602112, step=784, advanced=True),
                io.Int.Input("segment_tokens", default=192, min=32, max=1024, step=32, advanced=True),
                io.Int.Input("summary_tokens", default=512, min=64, max=2048, step=64, advanced=True),
                io.Int.Input("chapter_size", default=12, min=2, max=64, step=1, advanced=True),
                io.String.Input(
                    "model_path",
                    default="",
                    advanced=True,
                    tooltip="Optional absolute path or path relative to a registered videochat3 model root. Overrides model.",
                ),
                io.Combo.Input("precision", options=["auto", "bf16", "fp16", "fp32"], default="auto"),
                io.Combo.Input(
                    "attention_backend",
                    options=["auto", "sdpa", "eager", "flash_attention_2"],
                    default="auto",
                    advanced=True,
                ),
                io.Boolean.Input(
                    "allow_download",
                    default=True,
                    advanced=True,
                    tooltip="Allow the pinned Hugging Face model revision to download during execution.",
                ),
                io.String.Input(
                    "revision",
                    default=MODEL_REVISION,
                    advanced=True,
                    tooltip="Pinned model-code revision. Changing it executes different remote Python code; do not trust revisions from unknown workflows.",
                ),
                io.Boolean.Input("resume", default=True, advanced=True),
                io.String.Input("output_prefix", default="videochat3/analysis", advanced=True),
            ],
            outputs=[
                io.String.Output("final_answer", display_name="Final answer"),
                io.String.Output("analysis_json", display_name="Analysis JSON"),
                io.String.Output("checkpoint_path", display_name="Checkpoint path"),
            ],
        )

    @classmethod
    def validate_inputs(
        cls,
        video,
        model,
        prompt,
        chunk_seconds,
        nframes,
        max_pixels,
        segment_tokens,
        summary_tokens,
        chapter_size,
        model_path,
        precision,
        attention_backend,
        allow_download,
        revision,
        resume,
        output_prefix,
    ):
        if nframes % 2:
            return "nframes must be even"
        if not revision.strip():
            return "revision cannot be empty"
        try:
            resolve_model_source(model, model_path)
        except (ValueError, FileNotFoundError) as error:
            return str(error)
        return validate_output_prefix(output_prefix) or True

    @classmethod
    def execute(
        cls,
        video,
        model,
        prompt,
        chunk_seconds,
        nframes,
        max_pixels,
        segment_tokens,
        summary_tokens,
        chapter_size,
        model_path,
        precision,
        attention_backend,
        allow_download,
        revision,
        resume,
        output_prefix,
    ):
        video_path = temporary_path = None
        model_source, is_local = resolve_model_source(model, model_path)
        runtime_config = VideoChat3RuntimeOptions(
            model_source=model_source,
            revision=revision.strip(),
            precision=precision,
            attention_backend=attention_backend,
            allow_download=allow_download,
            is_local=is_local,
        )
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        try:
            video_path, source_start, duration, identity, temporary_path = materialize_video(video)
            options = {
                "prompt": prompt,
                "source_start": source_start,
                "duration": duration,
                "chunk_seconds": chunk_seconds,
                "nframes": nframes,
                "max_pixels": max_pixels,
                "segment_tokens": segment_tokens,
                "summary_tokens": summary_tokens,
                "chapter_size": chapter_size,
                "runtime": runtime_config.identity(),
            }
            output_path = checkpoint_path(output_prefix, identity, options)
            api = ComfyAPISync()
            state = analyze_video(
                video_path=video_path,
                source_identity=identity,
                source_start=source_start,
                duration=duration,
                prompt=prompt,
                checkpoint_path=output_path,
                chunk_seconds=chunk_seconds,
                nframes=nframes,
                max_pixels=max_pixels,
                segment_tokens=segment_tokens,
                summary_tokens=summary_tokens,
                chapter_size=chapter_size,
                runtime_config=runtime_config,
                resume=resume,
                progress=api.execution.set_progress,
            )
            analysis_json = json.dumps(state, ensure_ascii=False, indent=2)
            return io.NodeOutput(
                state["final_answer"],
                analysis_json,
                str(output_path),
                ui=ui.PreviewText(state["final_answer"]),
            )
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
            model_management.soft_empty_cache()
