"""
Gemma4MusicVideoKeyframes — ComfyUI Node

Generates A/B keyframe pose prompts for a music-video timeline, one pair
per song segment. Output is strict markdown designed for Qwen Edit or
similar pose-driven keyframe generators.

Uses the shared llama_backend for server lifecycle.
"""

import os
import re
import threading
import time

from . import llama_backend
from . import prompts as _prompts

# System prompt is sourced from the central prompts.py module.
SYSTEM_MUSICVIDEO_KEYFRAMES = _prompts.KEYFRAMES_MUSICVIDEO


def parse_timeline_markdown(text: str) -> list:
    """Parse the strict keyframe markdown into a structured list of segments.

    Returns a list of dicts with keys: number, name, duration, keyframe_a,
    keyframe_b, camera. Robust to minor format variations (extra whitespace,
    missing trailing segments) — silently skips unparseable blocks.
    """
    if not text or text.startswith("❌") or text.startswith("⚠️"):
        return []

    # Split at "## Segment" boundaries so we can parse one block at a time.
    chunks = re.split(r"(?=^##\s+Segment\s+)", text, flags=re.MULTILINE)
    segments = []
    header_re = re.compile(
        r"^##\s+Segment\s+(\d+)\s*[—\-–]\s*(.+?)(?:\s*\(([\d.]+)\s*s\))?\s*$",
        re.MULTILINE,
    )
    a_re = re.compile(r"Keyframe\s+A[^\n]*\n+```[^\n]*\n(.+?)\n```", re.DOTALL | re.IGNORECASE)
    b_re = re.compile(r"Keyframe\s+B[^\n]*\n+```[^\n]*\n(.+?)\n```", re.DOTALL | re.IGNORECASE)
    cam_re = re.compile(r"\*\*Camera:?\*\*\s*(.+?)(?:\n|$)", re.IGNORECASE)

    for chunk in chunks:
        if "Segment" not in chunk:
            continue
        h = header_re.search(chunk)
        a = a_re.search(chunk)
        b = b_re.search(chunk)
        if not (h and a and b):
            continue
        duration = float(h.group(3)) if h.group(3) else 0.0
        cam_m = cam_re.search(chunk)
        segments.append({
            "number": int(h.group(1)),
            "name": h.group(2).strip(),
            "duration": duration,
            "keyframe_a": a.group(1).strip(),
            "keyframe_b": b.group(1).strip(),
            "camera": cam_m.group(1).strip() if cam_m else "",
        })
    return segments


EXAMPLE_STRUCTURE = """intro | 8 | arms slowly raising from sides, instrumental
verse | 16 | contrapposto hip sway, bust shots for sung lines
chorus | 12 | open arms, head tilted back, singing wide
verse | 16 | opposite hip sway, contemplative bust shots
chorus | 12 | arms fully open, head back, belting
outro | 6 | arms lowering, slight head bow
outro | 6 | bust, eyes half-closed, head slightly down
outro | 4 | close-up, eyes nearly closed, mouth barely open"""


def _timeline_to_prompts_list(timeline: list) -> list:
    """Flatten a timeline into [A1, B1, A2, B2, ...] for list-aware selectors."""
    out = []
    for seg in timeline:
        out.append(seg.get("keyframe_a", ""))
        out.append(seg.get("keyframe_b", ""))
    return out


def _append_suffix(text: str, suffix: str) -> str:
    """Add `suffix` to a single prompt, separated by ', ' if both are non-empty."""
    text = (text or "").rstrip().rstrip(",").rstrip()
    suffix = (suffix or "").strip()
    if not suffix:
        return text
    if not text:
        return suffix
    return f"{text}, {suffix}"


def _apply_suffix_to_outputs(markdown: str, timeline: list, suffix: str):
    """Append `suffix` to every Keyframe A/B in all three output forms.

    Returns (new_markdown, new_timeline, new_prompts_list). The markdown is
    rewritten by re-injecting the suffix inside each fenced A/B block so the
    human-readable output stays consistent with the structured ones.
    """
    suffix = (suffix or "").strip()
    if not suffix:
        return markdown, timeline, _timeline_to_prompts_list(timeline)

    # Update structured timeline first.
    new_timeline = []
    for seg in timeline:
        s = dict(seg)
        s["keyframe_a"] = _append_suffix(s.get("keyframe_a", ""), suffix)
        s["keyframe_b"] = _append_suffix(s.get("keyframe_b", ""), suffix)
        new_timeline.append(s)

    # Rewrite the markdown by replacing the body of every fenced block that
    # follows a "Keyframe A/B" header with its suffixed version.
    def _rewrite(match):
        header = match.group(1)
        opening_fence = match.group(2)
        body = match.group(3)
        closing_fence = match.group(4)
        return f"{header}{opening_fence}{_append_suffix(body, suffix)}\n{closing_fence}"

    new_markdown = re.sub(
        r"(Keyframe\s+[AB][^\n]*\n+)(```[^\n]*\n)(.+?)\n(```)",
        _rewrite,
        markdown,
        flags=re.DOTALL | re.IGNORECASE,
    )

    return new_markdown, new_timeline, _timeline_to_prompts_list(new_timeline)


class Gemma4MusicVideoKeyframes:
    """Music-video keyframe pose-pair generator (A/B per segment)."""

    _last_output = ""
    _last_timeline = []
    _last_prompts = []

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (["PREVIEW", "SEND"],),
                "song_structure": ("STRING", {
                    "multiline": True,
                    "default": EXAMPLE_STRUCTURE,
                    "placeholder": (
                        "One segment per line, free-form. Suggested format:\n"
                        "Segment Name | duration | movement style"
                    ),
                }),
                "subject_reference": ("STRING", {
                    "multiline": False,
                    "default": "woman from image 1",
                    "tooltip": (
                        "Subject reference used at the start of every keyframe prompt. "
                        "For Qwen Edit with image refs, use 'woman from image 1' or similar. "
                        "You can replace with a LoRA trigger word or short character description."
                    ),
                }),
                "extra_direction": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "Optional: global direction (e.g. 'slow languid energy', 'keep left hand near mic throughout')...",
                }),
                "prompt_suffix": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "Optional: text appended to EVERY keyframe prompt after generation. Useful for Qwen Edit lock-down: 'keep skin tone, lighting and color temperature unchanged'.",
                    "tooltip": (
                        "Text appended to every Keyframe A and Keyframe B prompt AFTER Gemma "
                        "generates them. Gemma never sees this — so it does not pollute the "
                        "pose generation. Used for downstream model directives that should be "
                        "constant across the whole timeline (e.g. 'preserve image color, "
                        "lighting, and clothing exactly as in the reference image')."
                    ),
                }),
                "use_image": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Send a reference image of the subject to Gemma for pose grounding. Requires mmproj.",
                }),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Subject reference image. Used when use_image is ON."}),
                "llama_server_url": ("STRING", {
                    "default": "http://127.0.0.1:8080",
                    "tooltip": "llama-server base URL.",
                }),
                "gguf_model": (
                    llama_backend.scan_models_folder(),
                    {
                        "default": llama_backend.scan_models_folder()[0],
                        "tooltip": "Main GGUF model. mmproj auto-loaded if present and use_image is ON.",
                    },
                ),
                "max_tokens": ("INT", {
                    "default": 3000, "min": 500, "max": 8000, "step": 100,
                    "tooltip": "Token budget for the full timeline. Bump if output is truncated.",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.9, "min": 0.1, "max": 1.5, "step": 0.05,
                    "tooltip": "Higher = richer detail and more varied A/B descriptions. 0.9 is a good default for pose work with the new detail rules.",
                }),
                "seed": ("INT", {
                    "default": 0, "min": 0, "max": 2**31 - 1, "step": 1,
                    "tooltip": "Seed for deterministic generation. 0 = random each run. Same seed + same inputs = same output.",
                }),
                "kill_server_on_send": ("BOOLEAN", {
                    "default": True,
                    "tooltip": (
                        "SEND kills llama-server to free VRAM. Turn OFF if you chain this node "
                        "into the Video Prompt Generator — the downstream node will reuse the server."
                    ),
                }),
            },
        }

    RETURN_TYPES = ("STRING", "KEYFRAME_TIMELINE", "STRING",)
    RETURN_NAMES = ("keyframes_markdown", "timeline", "prompts",)
    # `prompts` is a flat STRING list: [A1, B1, A2, B2, ...] — one entry
    # per keyframe, in order. Use a list-aware selector node to pick one.
    OUTPUT_IS_LIST = (False, False, True,)
    FUNCTION = "execute"
    CATEGORY = "LoRa-Daddy/Gemma4"
    OUTPUT_NODE = True

    def execute(self, mode, song_structure, subject_reference, extra_direction,
                prompt_suffix, use_image, image=None,
                llama_server_url="http://127.0.0.1:8080",
                gguf_model="", max_tokens=3000, temperature=0.9,
                seed=0, kill_server_on_send=True):

        llama_server_url = (llama_server_url or "http://127.0.0.1:8080").rstrip("/")

        if gguf_model and gguf_model != "No GGUFs found in C:\\models\\":
            if "mmproj" in gguf_model.lower():
                return (f"❌ '{gguf_model}' is an mmproj file, not a main model.", [], [])
            model_path = os.path.join(llama_backend.MODELS_DIR, gguf_model)
        else:
            found = [
                f for f in os.listdir(llama_backend.MODELS_DIR)
                if f.endswith(".gguf") and "mmproj" not in f.lower()
            ] if os.path.isdir(llama_backend.MODELS_DIR) else []
            if not found:
                return ("❌ No GGUF files found in C:\\models\\.", [], [])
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
                return (llama_exe, [], [])

            boot_status = llama_backend.ensure_running(
                llama_server_url, llama_exe, model_path, want_vision=use_image
            )
            print(f"[Gemma4MusicVideo] {boot_status}")
            if boot_status.startswith("❌"):
                return (boot_status, [], [])

            image_path = None
            if use_image and image is not None:
                try:
                    image_path = llama_backend.tensor_to_tempfile(image)
                except Exception as e:
                    print(f"[Gemma4MusicVideo] Image conversion failed: {e}")

            subject = subject_reference.strip() or "woman from image 1"
            system_prompt = SYSTEM_MUSICVIDEO_KEYFRAMES.replace("{SUBJECT_REF}", subject)

            user_message_parts = [
                f"Subject reference token to use at start of every keyframe prompt: {subject}",
                "",
                "Song structure (one segment per line):",
                song_structure.strip(),
            ]
            if extra_direction and extra_direction.strip():
                user_message_parts += ["", "Additional direction:", extra_direction.strip()]
            user_message_parts += [
                "",
                "Output the full keyframe timeline now. Start immediately with '---' for the first segment. No preamble."
            ]
            user_message = "\n".join(user_message_parts)

            output = llama_backend.call_chat(
                server_url=llama_server_url,
                system_prompt=system_prompt,
                user_text=user_message,
                image_path=image_path,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.95,
                top_k=64,
                seed=seed if seed > 0 else -1,
            )

            if image_path and os.path.exists(image_path):
                try:
                    os.unlink(image_path)
                except Exception:
                    pass

            output = self._clean(output)
            timeline = parse_timeline_markdown(output) if not output.startswith("❌") else []
            prompts = _timeline_to_prompts_list(timeline)

            # Append the user-supplied suffix to every keyframe prompt
            # (post-generation — Gemma never sees it). Touches all 3 outputs.
            if not output.startswith("❌") and prompt_suffix and prompt_suffix.strip():
                output, timeline, prompts = _apply_suffix_to_outputs(
                    output, timeline, prompt_suffix
                )

            if not output.startswith("❌"):
                Gemma4MusicVideoKeyframes._last_output = output
                Gemma4MusicVideoKeyframes._last_timeline = timeline
                Gemma4MusicVideoKeyframes._last_prompts = prompts

            print(f"\n{'='*60}")
            print(f"GEMMA4 MUSIC VIDEO KEYFRAMES — parsed {len(timeline)} segments ({len(prompts)} keyframe prompts)")
            print("PREVIEW (stored — switch to SEND to emit):")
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

            return (output, timeline, prompts)

        # SEND
        if not Gemma4MusicVideoKeyframes._last_output:
            return ("❌ No output stored yet. Run PREVIEW first.", [], [])
        final = Gemma4MusicVideoKeyframes._last_output
        final_timeline = Gemma4MusicVideoKeyframes._last_timeline
        final_prompts = Gemma4MusicVideoKeyframes._last_prompts
        if kill_server_on_send:
            llama_backend.kill_server()
        else:
            print("[Gemma4MusicVideo] kill_server_on_send is OFF — leaving llama-server running for downstream node.")
        return (final, final_timeline, final_prompts)

    @staticmethod
    def _clean(text: str) -> str:
        """Light cleanup only — the structured markdown must be preserved verbatim."""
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
    "Gemma4MusicVideoKeyframes": Gemma4MusicVideoKeyframes,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Gemma4MusicVideoKeyframes": "🎵 Gemma4 Music Video Keyframes",
}
