from __future__ import annotations

import gc
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor


MODEL_ID = "MCG-NJU/VideoChat3-4B"
MODEL_REVISION = "37fa901ec5913f84bc31108ebc1e60ad1903634c"
PRECISION_DTYPES = {
    "auto": "auto",
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


@dataclass(frozen=True)
class VideoChat3RuntimeOptions:
    model_source: str
    revision: str
    precision: str
    attention_backend: str
    allow_download: bool
    is_local: bool

    def identity(self, resolved_backend: str | None = None) -> dict[str, Any]:
        return {
            "model_source": self.model_source,
            "model_revision": None if self.is_local else self.revision,
            "precision": self.precision,
            "attention_backend": resolved_backend or choose_attention_backend(self.attention_backend),
            "allow_download": self.allow_download,
            "is_local": self.is_local,
        }


def choose_attention_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except ImportError:
        return "sdpa"


def load_runtime(runtime_config: VideoChat3RuntimeOptions, attention_backend: str):
    if not torch.cuda.is_available():
        raise RuntimeError("VideoChat3-4B requires a CUDA-capable NVIDIA GPU")
    if runtime_config.precision not in PRECISION_DTYPES:
        raise ValueError(f"Unsupported precision: {runtime_config.precision}")
    source_kwargs = {
        "trust_remote_code": True,
        "local_files_only": runtime_config.is_local or not runtime_config.allow_download,
    }
    if not runtime_config.is_local:
        source_kwargs["revision"] = runtime_config.revision
    config = AutoConfig.from_pretrained(runtime_config.model_source, **source_kwargs)
    config.vision_config.attn_impl = attention_backend
    model = AutoModelForCausalLM.from_pretrained(
        runtime_config.model_source,
        config=config,
        dtype=PRECISION_DTYPES[runtime_config.precision],
        device_map="auto",
        **source_kwargs,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(runtime_config.model_source, **source_kwargs)
    return model, processor


def prepare_inputs(model, processor, messages: list[dict[str, Any]]):
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos, video_kwargs = process_vision_info(
        messages,
        image_patch_size=14,
        return_video_kwargs=True,
        return_video_metadata=True,
    )
    video_metadatas = None
    if videos is not None:
        videos, video_metadatas = zip(*videos)
        videos, video_metadatas = list(videos), list(video_metadatas)
    inputs = processor(
        text=chat_text,
        images=images,
        videos=videos,
        video_metadata=video_metadatas,
        do_resize=False,
        return_tensors="pt",
        **(video_kwargs or {}),
    )
    inputs = inputs.to(model.device)
    if hasattr(model, "dtype"):
        inputs = inputs.to(model.dtype)
    return inputs


def generate(model, processor, inputs, max_new_tokens: int) -> str:
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = [output[len(source) :] for source, output in zip(inputs.input_ids, output_ids)]
    return processor.tokenizer.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


def analyze_segment(
    model,
    processor,
    video_path: Path,
    prompt: str,
    start: float,
    end: float,
    nframes: int,
    max_pixels: int,
    segment_tokens: int,
) -> str:
    segment_prompt = (
        f"The visible source-video range is {format_time(start)} to {format_time(end)}. "
        f"User goal: {prompt}\n"
        "Describe only evidence visible in the sampled frames. Include temporal order, actions, scene changes, "
        "on-screen text, and uncertainty. Do not write numerical timestamps; use beginning, middle, and end "
        "to describe order. The caller will attach the authoritative source-video range."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": str(video_path),
                    "video_start": start,
                    "video_end": end,
                    "nframes": nframes,
                    "max_pixels": max_pixels,
                },
                {"type": "text", "text": segment_prompt},
            ],
        }
    ]
    return generate(model, processor, prepare_inputs(model, processor, messages), segment_tokens)


def synthesize(model, processor, source_text: str, instruction: str, max_new_tokens: int) -> str:
    messages = [{"role": "user", "content": [{"type": "text", "text": instruction + "\n\n" + source_text}]}]
    return generate(model, processor, prepare_inputs(model, processor, messages), max_new_tokens)


def format_time(seconds: float) -> str:
    total = max(0, round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def segment_text(segment: dict[str, Any]) -> str:
    return f"[{segment['start_time']}–{segment['end_time']}] {segment['answer']}"


def analyze_video(
    *,
    video_path: Path,
    source_identity: dict[str, Any],
    source_start: float,
    duration: float,
    prompt: str,
    checkpoint_path: Path,
    chunk_seconds: float,
    nframes: int,
    max_pixels: int,
    segment_tokens: int,
    summary_tokens: int,
    chapter_size: int,
    runtime_config: VideoChat3RuntimeOptions,
    resume: bool,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    backend = choose_attention_backend(runtime_config.attention_backend)
    run_identity = {
        "source": source_identity,
        "source_start_seconds": round(source_start, 3),
        "duration_seconds": round(duration, 3),
        "runtime": runtime_config.identity(backend),
        "chunk_seconds": chunk_seconds,
        "nframes": nframes,
        "max_pixels": max_pixels,
        "segment_tokens": segment_tokens,
        "summary_tokens": summary_tokens,
        "chapter_size": chapter_size,
        "prompt": prompt,
    }
    state = {
        "schema_version": 1,
        "run": run_identity,
        "segments": [],
        "chapters": [],
        "final_answer": None,
        "elapsed_seconds": 0.0,
        "peak_cuda_memory_gib": None,
    }
    if checkpoint_path.exists() and resume:
        state = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if state.get("run") != run_identity:
            raise ValueError(f"Checkpoint settings do not match: {checkpoint_path}")
        if state.get("final_answer"):
            state["resumed"] = True
            return state

    started = time.perf_counter()
    source_end = source_start + duration
    segment_count = math.ceil(duration / chunk_seconds)
    chapter_count = math.ceil(segment_count / chapter_size) if segment_count > 1 else 0
    total_steps = segment_count + chapter_count + (1 if segment_count > 1 else 0)
    completed_steps = len(state["segments"]) + len(state["chapters"])
    if progress:
        progress(completed_steps, total_steps)

    torch.cuda.reset_peak_memory_stats()
    model = processor = None
    try:
        model, processor = load_runtime(runtime_config, backend)
        completed_segments = {segment["index"] for segment in state["segments"]}
        for index in range(segment_count):
            if index in completed_segments:
                continue
            start = source_start + index * chunk_seconds
            end = min(source_end, source_start + (index + 1) * chunk_seconds)
            answer = analyze_segment(
                model,
                processor,
                video_path,
                prompt,
                start,
                end,
                nframes,
                max_pixels,
                segment_tokens,
            )
            state["segments"].append(
                {
                    "index": index,
                    "start_seconds": round(start, 3),
                    "end_seconds": round(end, 3),
                    "start_time": format_time(start),
                    "end_time": format_time(end),
                    "answer": answer,
                }
            )
            state["segments"].sort(key=lambda item: item["index"])
            save_state(checkpoint_path, state)
            completed_steps += 1
            if progress:
                progress(completed_steps, total_steps)

        if segment_count == 1:
            state["final_answer"] = state["segments"][0]["answer"]
        else:
            completed_chapters = {chapter["index"] for chapter in state["chapters"]}
            for index in range(chapter_count):
                if index in completed_chapters:
                    continue
                group = state["segments"][index * chapter_size : (index + 1) * chapter_size]
                source = "\n".join(segment_text(segment) for segment in group)
                answer = synthesize(
                    model,
                    processor,
                    source,
                    "Merge these sampled observations into a faithful chapter summary. Treat only each bracketed range as an authoritative source-video timestamp; do not create timestamps inside a range. Preserve uncertainty and do not invent unseen events.",
                    summary_tokens,
                )
                state["chapters"].append(
                    {
                        "index": index,
                        "start_time": group[0]["start_time"],
                        "end_time": group[-1]["end_time"],
                        "answer": answer,
                    }
                )
                state["chapters"].sort(key=lambda item: item["index"])
                save_state(checkpoint_path, state)
                completed_steps += 1
                if progress:
                    progress(completed_steps, total_steps)
            chapter_source = "\n\n".join(
                f"Chapter {chapter['index'] + 1} [{chapter['start_time']}–{chapter['end_time']}]: {chapter['answer']}"
                for chapter in state["chapters"]
            )
            state["final_answer"] = synthesize(
                model,
                processor,
                chapter_source,
                f"Answer the user goal: {prompt}\nCreate one coherent final answer grounded only in the chapter summaries. Use only the bracketed source-video ranges; do not create timestamps inside a range. Note frame-sampling uncertainty.",
                summary_tokens,
            )
            completed_steps += 1
            if progress:
                progress(completed_steps, total_steps)

        state["elapsed_seconds"] = round(time.perf_counter() - started, 2)
        state["peak_cuda_memory_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        state["resumed"] = False
        save_state(checkpoint_path, state)
        return state
    finally:
        if model is not None:
            model.to("cpu")
            del model
        if processor is not None:
            del processor
        gc.collect()
