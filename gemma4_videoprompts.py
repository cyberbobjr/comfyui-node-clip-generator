"""
Gemma4VideoPromptGenerator — ComfyUI Node

Consumes a KEYFRAME_TIMELINE (from Gemma4MusicVideoKeyframes) and produces
one video motion prompt per segment, formatted for a chosen video model
(LTX 2.3, Wan 2.2, Kling, Runway Gen-3, or generic cinematic).

Each keyframe pair A/B becomes start_frame → end_frame for a video model;
this node writes the MOTION description that goes with it.

Uses the shared llama_backend for server lifecycle.
"""

import os
import re
import threading
import time

from . import llama_backend
from . import prompts as _prompts

# System prompts live in prompts.py — one source of truth for every Gemma4 node.
SYSTEM_LTX = _prompts.VIDEO_LTX
SYSTEM_WAN = _prompts.VIDEO_WAN
SYSTEM_KLING = _prompts.VIDEO_KLING
SYSTEM_RUNWAY = _prompts.VIDEO_RUNWAY
SYSTEM_GENERIC = _prompts.VIDEO_GENERIC


def parse_video_prompts_markdown(text: str) -> list:
    """Extract just the fenced prompt body from each `## Segment ...` block.

    Returns a flat list of strings, one per segment, in order. Used as the
    `prompts` output for direct consumption by downstream video-gen nodes.
    """
    if not text or text.startswith("❌"):
        return []
    pattern = re.compile(
        r"##\s+Segment\s+\d+[^\n]*\n+```[^\n]*\n(.+?)\n```",
        re.DOTALL,
    )
    return [m.group(1).strip() for m in pattern.finditer(text)]


# Per-target dropdown — keys are dropdown labels, values map to the system
# prompt that will be sent to Gemma when the user picks that target.
TARGET_VIDEO_MODELS = {
    "🎬 LTX 2.3 (cinematic + audio)": SYSTEM_LTX,
    "🎬 Wan 2.2 (motion-first cinematic)": SYSTEM_WAN,
    "🎥 Kling (plain descriptive)": SYSTEM_KLING,
    "🎥 Runway Gen-3 (structured shot)": SYSTEM_RUNWAY,
    "🎞 Generic cinematic": SYSTEM_GENERIC,
}


def _format_timeline_for_prompt(timeline: list) -> str:
    """Render the KEYFRAME_TIMELINE list into readable input for the LLM."""
    lines = []
    for seg in timeline:
        lines.append(f"Segment {seg['number']} — {seg['name']} ({seg.get('duration', 0)}s)")
        lines.append(f"  Camera: {seg.get('camera', '')}")
        lines.append(f"  Keyframe A: {seg.get('keyframe_a', '')}")
        lines.append(f"  Keyframe B: {seg.get('keyframe_b', '')}")
        lines.append("")
    return "\n".join(lines)


class Gemma4VideoPromptGenerator:
    """Generate one video motion prompt per keyframe pair, formatted for a target video model."""

    _last_output = ""
    _last_prompts = []

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (["PREVIEW", "SEND"],),
                "timeline": ("KEYFRAME_TIMELINE",),
                "target_video_model": (
                    list(TARGET_VIDEO_MODELS.keys()),
                    {
                        "default": list(TARGET_VIDEO_MODELS.keys())[0],
                        "tooltip": "Which video model to format prompts for. Each has its own preferred prompt style.",
                    },
                ),
                "global_motion_style": ("STRING", {
                    "multiline": True,
                    "default": "slow languid cinematic energy, subtle camera movements, intimate framing",
                    "tooltip": "Global motion/mood direction applied to every segment.",
                }),
                "seed": ("INT", {
                    "default": 0, "min": 0, "max": 2**31 - 1, "step": 1,
                    "tooltip": "Seed for deterministic generation. 0 = random each run. Same seed + same inputs = same output.",
                }),
            },
            "optional": {
                "llama_server_url": ("STRING", {
                    "default": "http://127.0.0.1:8080",
                    "tooltip": "llama-server base URL.",
                }),
                "gguf_model": (
                    llama_backend.scan_models_folder(),
                    {
                        "default": llama_backend.scan_models_folder()[0],
                        "tooltip": "Main GGUF model (same as upstream node usually).",
                    },
                ),
                "max_tokens": ("INT", {
                    "default": 4000, "min": 500, "max": 12000, "step": 100,
                    "tooltip": "Token budget. Bump if the output is truncated.",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.85, "min": 0.1, "max": 1.5, "step": 0.05,
                    "tooltip": "0.8–0.95 works well for cinematic prose.",
                }),
                "kill_server_on_send": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "SEND kills llama-server to free VRAM. This is typically the last LLM node in the chain.",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING",)
    RETURN_NAMES = ("video_prompts_markdown", "prompts",)
    # `prompts` is a STRING list: each item is one segment's video prompt.
    # Downstream list-aware nodes (e.g. Impact Pack "String Selector",
    # WAS Suite "Text from List") can pick one prompt by index from this.
    OUTPUT_IS_LIST = (False, True,)
    FUNCTION = "execute"
    CATEGORY = "LoRa-Daddy/Gemma4"
    OUTPUT_NODE = True

    def execute(self, mode, timeline, target_video_model, global_motion_style,
                seed, llama_server_url="http://127.0.0.1:8080", gguf_model="",
                max_tokens=4000, temperature=0.85, kill_server_on_send=True):

        if not timeline or len(timeline) == 0:
            return ("❌ No timeline provided. Wire this node to the 'timeline' output of Gemma4 Music Video Keyframes.", [])

        llama_server_url = (llama_server_url or "http://127.0.0.1:8080").rstrip("/")

        if gguf_model and gguf_model != "No GGUFs found in C:\\models\\":
            if "mmproj" in gguf_model.lower():
                return (f"❌ '{gguf_model}' is an mmproj file, not a main model.", [])
            model_path = os.path.join(llama_backend.MODELS_DIR, gguf_model)
        else:
            found = [
                f for f in os.listdir(llama_backend.MODELS_DIR)
                if f.endswith(".gguf") and "mmproj" not in f.lower()
            ] if os.path.isdir(llama_backend.MODELS_DIR) else []
            if not found:
                return ("❌ No GGUF files found in C:\\models\\.", [])
            model_path = os.path.join(llama_backend.MODELS_DIR, found[0])

        if mode == "PREVIEW":
            try:
                import comfy.model_management as _mm
                _mm.unload_all_models()
                _mm.soft_empty_cache()
            except Exception:
                pass
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass

            llama_exe = llama_backend.find_or_install_llama()
            if llama_exe.startswith("❌"):
                return (llama_exe, [])

            boot_status = llama_backend.ensure_running(
                llama_server_url, llama_exe, model_path, want_vision=False
            )
            print(f"[Gemma4VideoPrompts] {boot_status}")
            if boot_status.startswith("❌"):
                return (boot_status, [])

            system_prompt = TARGET_VIDEO_MODELS.get(target_video_model, SYSTEM_GENERIC)

            user_parts = [
                f"Target video model: {target_video_model}",
                "",
            ]
            if global_motion_style and global_motion_style.strip():
                user_parts += [f"Global motion style to apply to every segment:\n{global_motion_style.strip()}", ""]
            user_parts += [
                f"Keyframe timeline ({len(timeline)} segments):",
                "",
                _format_timeline_for_prompt(timeline),
                "",
                f"Write one video motion prompt per segment, in the exact format specified in the system prompt. {len(timeline)} segments total. Begin now.",
            ]
            user_message = "\n".join(user_parts)

            output = llama_backend.call_chat(
                server_url=llama_server_url,
                system_prompt=system_prompt,
                user_text=user_message,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.95,
                top_k=64,
                seed=seed if seed > 0 else -1,
            )

            output = self._clean(output)
            prompts = parse_video_prompts_markdown(output) if not output.startswith("❌") else []

            if not output.startswith("❌"):
                Gemma4VideoPromptGenerator._last_output = output
                Gemma4VideoPromptGenerator._last_prompts = prompts

            print(f"\n{'='*60}")
            print(f"GEMMA4 VIDEO PROMPTS — {target_video_model} — parsed {len(prompts)} prompts")
            print(f"PREVIEW ({len(timeline)} segments — switch to SEND to emit):")
            print(f"{'='*60}")
            print(output[:800] + ("..." if len(output) > 800 else ""))
            print(f"{'='*60}\n")

            def _delayed_interrupt():
                time.sleep(1.5)
                try:
                    import comfy.model_management as mm
                    mm.interrupt_current_processing()
                    return
                except Exception:
                    pass
                try:
                    from nodes import interrupt_processing
                    interrupt_processing()
                    return
                except Exception:
                    pass
                try:
                    import execution
                    execution.interrupt_processing_bool = True
                except Exception:
                    pass
            threading.Thread(target=_delayed_interrupt, daemon=True).start()

            return (output, prompts)

        # SEND
        if not Gemma4VideoPromptGenerator._last_output:
            return ("❌ No output stored yet. Run PREVIEW first.", [])
        final = Gemma4VideoPromptGenerator._last_output
        final_prompts = Gemma4VideoPromptGenerator._last_prompts
        if kill_server_on_send:
            llama_backend.kill_server()
        else:
            print("[Gemma4VideoPrompts] kill_server_on_send is OFF — leaving llama-server running.")
        return (final, final_prompts)

    @staticmethod
    def _clean(text: str) -> str:
        if text.startswith("❌"):
            return text
        text = text.strip()
        # Strip an outer code fence if the model wrapped the whole thing
        if text.startswith("```") and text.endswith("```"):
            lines = text.split("\n")
            if len(lines) >= 3:
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]
                text = "\n".join(lines).strip()
        return text


NODE_CLASS_MAPPINGS = {
    "Gemma4VideoPromptGenerator": Gemma4VideoPromptGenerator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Gemma4VideoPromptGenerator": "🎬 Gemma4 Video Prompt Generator",
}
