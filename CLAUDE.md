# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A set of ComfyUI custom nodes powered by a local `llama-server` (llama.cpp) running a Gemma 4 GGUF:

- **`Gemma4PromptGen`** — multi-model scene-to-prompt engineer for six generators (LTX 2.3, Wan 2.2, Flux.1, SDXL, Pony XL, SD 1.5).
- **`Gemma4MusicVideoKeyframes`** — produces A/B keyframe pose prompts for a music-video timeline (Qwen Edit flavour). Outputs a **structured `KEYFRAME_TIMELINE`** (list of dicts) in addition to the markdown.
- **`Gemma4VideoPromptGenerator`** — consumes a `KEYFRAME_TIMELINE` and produces one video motion prompt per segment, formatted for a chosen video model (LTX 2.3, Wan 2.2, Kling, Runway Gen-3, generic).

All nodes share a single running `llama-server` process via `llama_backend.py`. No test suite, no build step, Windows-only. Drop into `ComfyUI/custom_nodes/` and restart ComfyUI. `setup_gemma4_promptld.bat` installs llama-server + default GGUF.

## File layout

- `__init__.py` — merges `NODE_CLASS_MAPPINGS` from all node files; also exports `WEB_DIRECTORY`.
- `llama_backend.py` — **shared** server lifecycle + chat. Module-level state (`_llama_process`, `_llama_has_vision`) because llama-server is a single host-global resource. Public surface: `scan_models_folder()`, `check_health()`, `find_or_install_llama()`, `ensure_running(server_url, llama_exe, model_path, want_vision)`, `kill_server()`, `call_chat(..., seed=-1)`, `tensor_to_tempfile(image)`. Constants: `LLAMA_INSTALL_DIR`, `MODELS_DIR`, `LLAMA_RELEASE_URL`.
- **`prompts.py`** — **single source of truth for every system prompt** in this package (~580 lines of pure prose). Naming convention `<NAMESPACE>_<TARGET>` to avoid collisions: `SCENE_LTX/WAN/FLUX/SDXL/PONY/SD15/LTX_SCREENPLAY` (Gemma4PromptGen), `KEYFRAMES_MUSICVIDEO` (keyframes node), `VIDEO_LTX/WAN/KLING/RUNWAY/GENERIC` (video-prompt node). Each node file imports these and creates a short local alias (e.g. `SYSTEM_LTX = _prompts.SCENE_LTX`) so the rest of the node code reads naturally. **Edit prose here when tuning model output**, not in the node files.
- `gemma4_prompt_gen.py` — the scene-to-prompt node (~2300 lines, mostly preset dicts now that prompts are extracted). Thin `self._foo()` wrappers delegate to the backend.
- `gemma4_musicvideo.py` — the music-video keyframe node (~330 lines) + `parse_timeline_markdown()` and `_timeline_to_prompts_list()` helpers.
- `gemma4_videoprompts.py` — the video-prompt node (~280 lines) + `parse_video_prompts_markdown()`. The `TARGET_VIDEO_MODELS` dict maps dropdown labels to the local `SYSTEM_*` aliases.
- `web/gemma4_musicvideo.js` — frontend extension for the keyframes node (dynamic segment editor).

## Architecture notes that span multiple files

### The backend is single-tenant

`llama_backend._llama_process` and `_llama_has_vision` are module-level globals. Both nodes read/write them. **There is one llama-server per host.** If a user opens two workflows that use different GGUFs, the second PREVIEW will happily reuse the first's server — this is intentional (avoids reload churn), but means you cannot run both nodes with different models concurrently without extending the backend to track requested model.

### Vision reload logic lives in the backend

`ensure_running(..., want_vision=True)` detects when the running server was booted text-only and automatically kills + relaunches it with `--mmproj`. `_llama_has_vision` is the source of truth. Don't reimplement this per-node — call `ensure_running` with the right `want_vision` flag.

### PREVIEW/SEND contract

PREVIEW is designed to halt execution — a background thread sleeps 1.5s then calls `interrupt_current_processing()` (with fallback APIs). This lets the user tweak the stored prompt and re-queue without re-running expensive downstream nodes.

The **music-video** (`Gemma4MusicVideoKeyframes`) and **video-prompt** (`Gemma4VideoPromptGenerator`) nodes each expose **a single pair of outputs** (markdown + structured). The old "preview_output / send_output" gate pair was removed: the pipeline interrupt already prevents downstream execution during PREVIEW, so the second redundant pin added no safety. The older `Gemma4PromptGen` node still keeps its `preview_prompt` / `send_prompt` split — do not change it unless you're touching that file intentionally.

SEND returns the stored last-output and **by default** calls `llama_backend.kill_server()` to free VRAM. The two music-video nodes expose `kill_server_on_send` (default True). When chaining `Gemma4MusicVideoKeyframes` → `Gemma4VideoPromptGenerator`, turn the upstream node's `kill_server_on_send` to **False** so the downstream node can reuse the running server without a reboot.

### Chaining keyframes → video prompts

```
[Music Video Keyframes]                              [Video Prompt Generator]
  keyframes_markdown (STRING)             human ─▶    video_prompts_markdown (STRING) ─▶ human/debug
  timeline (KEYFRAME_TIMELINE) ─────────────────▶ timeline
  prompts (STRING list, OUTPUT_IS_LIST)   selector ─▶ prompts (STRING list, OUTPUT_IS_LIST) ─▶ selector
```

Custom datatype + list outputs:

- **`KEYFRAME_TIMELINE`** — list of dicts with keys `number`, `name`, `duration`, `keyframe_a`, `keyframe_b`, `camera`. Produced by `parse_timeline_markdown()` from the LLM's markdown. The downstream node renders this back into a human-readable block via `_format_timeline_for_prompt()` before sending to Gemma — the LLM sees text, not JSON.
- **Keyframes node `prompts` (STRING + OUTPUT_IS_LIST)** — flat list `[A1, B1, A2, B2, …]`, one entry per keyframe, in order. Built by `_timeline_to_prompts_list()` from the parsed timeline. Use a list-aware selector to pick one specific keyframe (index `2*i` = A of segment i, `2*i+1` = B).
- **Video-prompt node `prompts` (STRING + OUTPUT_IS_LIST)** — flat list of strings, one per segment, produced by `parse_video_prompts_markdown()`. Just the fenced prompt body, no headers/durations/camera notes.

Both list outputs use ComfyUI's `OUTPUT_IS_LIST = (..., True, ...)` mechanism. Downstream **list-aware** nodes (Impact Pack `String Selector`, WAS Suite `Text from List`) receive the full list. Downstream **non-list-aware** nodes iterate — they're called once per item. Pick the consumer accordingly.

If you add another consumer/producer node for either type, keep the schema stable (or version it) so existing workflows don't silently break.

### Seed & idempotence

Every node accepts a `seed: INT` input (0 = random). The seed is forwarded to `llama_backend.call_chat(..., seed=...)` which sets `"seed"` in the llama-server payload. llama.cpp uses `-1` for random and any non-negative int for deterministic generation — we translate `0 → -1`, otherwise pass through. **Same seed + same inputs = same output**, provided the model and server config don't change.

### `Gemma4PromptGen` internals

Rough layout in `gemma4_prompt_gen.py`:

- **Preset dicts** at top: `ENVIRONMENT_PRESETS` (location/lighting/sound tuples), `ANIMATION_PRESETS` (character/location/tone universes), `TARGET_MODELS` (dropdown — emoji + name strings are the source of truth; substring matching like `"LTX"`, `"Wan"`, `"Flux"` drives `is_video_model()` / `has_audio()` / `get_system_prompt()`).
- **`SYSTEM_*` constants** (~line 1480–1770): one big system prompt per target model. This is where most "knowledge" lives — edits to output style happen here, not in the node class.
- **`get_system_prompt()`** routes by substring match and optionally prepends an animation-style preamble.
- **`_build_message()`** composes layered context in a fixed order: `/no_think` (image models only, disables Qwen CoT), system prompt, animation world, duration/arc guidance, image context note, environment, character lock, dialogue mode (detects singing/ASMR/talking from keywords), audio note, POV mode, then the user's instruction.
- **`_clean_output()`** strips `POSITIVE:/NEGATIVE:` blocks (SDXL/Pony/SD1.5 system prompts request both — we keep only the positive block for the wire), markdown fences, planner/summary responses, and common preamble junk.
- `_call_llama()` is a thin wrapper around `llama_backend.call_chat` that also strips Qwen/Gemma CoT artefacts. Hard-coded params: `temperature=1.0`, `top_p=0.95`, `top_k=64`, `max_tokens=800`.

### `Gemma4MusicVideoKeyframes` internals

Single big `SYSTEM_MUSICVIDEO_KEYFRAMES` constant encoding body-position rules (mandatory detail layers per shot type), movement continuity, A/B difference rules (A and B MUST differ; holds use named micro-motions like breath rise, finger extension, eye drift). `{SUBJECT_REF}` is a placeholder replaced with the user's `subject_reference` input at call time. Output format is strict markdown blocks (`## Segment N — name (Ns)` + fenced A/B prompts + Camera line) — the cleaner is intentionally minimal (only strips an outer code fence if the model wraps the whole response). No plan-detector, no negative block stripping. `max_tokens` defaults to 3000, `temperature` to 0.9 (the detail rules benefit from more variation than typical prompt work).

After the LLM call, `parse_timeline_markdown()` extracts a structured list of segment dicts for the `KEYFRAME_TIMELINE` output. It's tolerant to minor format drift (extra whitespace, missing trailing segments) and silently drops unparseable blocks.

### `Gemma4VideoPromptGenerator` internals

Takes a `KEYFRAME_TIMELINE` input (required) and formats one video motion prompt per segment. Five target-specific system prompts live in `TARGET_VIDEO_MODELS` dict: LTX (cinematic + audio layers, 50–80w), Wan (motion-first, 70–110w, no audio), Kling (plain English, 40–70w), Runway (structured shot, 50–90w, positive phrasing), Generic (50–80w). The timeline list is re-rendered as text via `_format_timeline_for_prompt()` before being sent to the LLM — the LLM sees human-readable "Segment N — name (Ns) / Camera / Keyframe A / Keyframe B" blocks, not raw JSON.

The cleaner is the same minimal outer-fence stripper as the keyframe node. No structured output on this side — only markdown — because the downstream consumer is a human or a text-to-video node that takes free text.

## Hard-coded platform assumptions

- **Windows-only**: `C:\llama\`, `C:\models\`, `CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS`, `taskkill /F /IM llama-server.exe`, `.bat` installer. Don't cross-platform-ise without a conversation.
- **GGUF dropdown populated at import time** by `llama_backend.scan_models_folder()` — new files in `C:\models\` require a ComfyUI restart to appear. The scanner **excludes files with `mmproj` in the name** from the main-model dropdown (they are not usable as main models — llama-server errors with `CLIP cannot be used as main model`).
- **Vision auto-detects mmproj** by scanning `C:\models\` for `*mmproj*.gguf` when `want_vision=True`. Off by default to save VRAM.
- **Images are downscaled to 512px JPEG q=75** before base64 encoding — intentional to avoid blowing context, not a quality oversight.
- **Server log** goes to `%TEMP%\gemma4_llama_server.log` with stderr merged. `ensure_running` detects immediate crashes and returns the log tail in the error string.

## Common edits

- **New target model for `Gemma4PromptGen`**: add a `SCENE_XYZ` constant in `prompts.py`, add an alias `SYSTEM_XYZ = _prompts.SCENE_XYZ` near the top of `gemma4_prompt_gen.py`, add the model to `TARGET_MODELS`, add a branch in `get_system_prompt()`, and update `is_video_model()` / `has_audio()` if relevant. Substring-match means the model key has to contain a unique token.
- **New environment or animation preset**: append to the respective dict. Environments are `(location, lighting, sound)` tuples (or `None` / `"RANDOM"`); animation presets are dicts with `style_tag`, `characters`, `locations`, `tone`.
- **New node type** (e.g., lyrics writer, scenarist): create `gemma4_<purpose>.py`, import `llama_backend`, follow the same PREVIEW/SEND pattern, expose `NODE_CLASS_MAPPINGS` + `NODE_DISPLAY_NAME_MAPPINGS`, merge in `__init__.py`. Reuse `llama_backend.call_chat()`; don't duplicate server lifecycle logic.
- **Tweak body-position rules for music-video**: edit `KEYFRAMES_MUSICVIDEO` in `prompts.py` (the alias `SYSTEM_MUSICVIDEO_KEYFRAMES` in the node file picks it up automatically). Don't touch the cleaner unless you change the output format — the current minimal cleaner is deliberate. If you change the markdown structure (headers, code-fence style), update `parse_timeline_markdown()` regexes to match, otherwise the structured output goes empty.
- **New target video model** for `Gemma4VideoPromptGenerator`: add a `VIDEO_XYZ` constant in `prompts.py`, alias it as `SYSTEM_XYZ = _prompts.VIDEO_XYZ` in `gemma4_videoprompts.py`, then add an entry to `TARGET_VIDEO_MODELS` dict. The dict key is the dropdown label (emoji + name).
- **Custom ComfyUI datatype** `KEYFRAME_TIMELINE` — just a string name, payload is a Python list of dicts. ComfyUI only uses the string to type-check wiring; no registration needed. If you add another consumer/producer node, keep the dict schema (`number`, `name`, `duration`, `keyframe_a`, `keyframe_b`, `camera`) stable, or version it.

## ComfyUI custom-node reference (quick cheatsheet)

Distilled from https://docs.comfy.org/custom-nodes. Cross-check against the live docs for anything missing here.

### Package-level exports (in `__init__.py`)

| Export | Required | Purpose |
|--------|----------|---------|
| `NODE_CLASS_MAPPINGS` | yes | `{unique_key: NodeClass}` — unique across the whole Comfy install |
| `NODE_DISPLAY_NAME_MAPPINGS` | no | `{unique_key: "Display Name"}`, falls back to the unique key if absent |
| `WEB_DIRECTORY` | no (yes if you ship JS) | Path relative to `__init__.py`; every `.js` under it auto-loads in the frontend |
| `__all__` | recommended | List the exports you want Python to pick up |

### Node class contract

| Attribute | Kind | Notes |
|-----------|------|-------|
| `INPUT_TYPES` | `@classmethod` | Returns `{"required": {...}, "optional": {...}, "hidden": {...}}`. Each entry is `(TYPE_STRING, options_dict)`. |
| `RETURN_TYPES` | tuple | Strings (e.g. `("STRING", "IMAGE")`). Trailing comma required for single output. |
| `RETURN_NAMES` | tuple | Optional; labels for the output pins. |
| `FUNCTION` | str | Name of the method Comfy will call. Receives inputs as kwargs, must return a tuple matching `RETURN_TYPES`. |
| `CATEGORY` | str | Menu path in the "Add Node" browser. |
| `OUTPUT_NODE` | bool | `True` = node runs even without downstream consumers (side-effect nodes). Both nodes in this repo set it. |
| `IS_CHANGED` | `@classmethod` | Return a hash/value that changes when re-execution is needed. Return `float("NaN")` to force re-run every queue. |
| `VALIDATE_INPUTS` | `@classmethod` | Pre-run validation; return `True` or an error string. Accept `input_types=` kwarg to bypass type checks for wildcards. |

### Hidden inputs

Values are **injected automatically** by Comfy when you declare them in `INPUT_TYPES["hidden"]`. Useful when a node needs graph context:

- `UNIQUE_ID` — the node's client-side id
- `PROMPT` — the full prompt dict sent by the client
- `EXTRA_PNGINFO` — mutate to embed data into saved PNGs, or pass info to other nodes
- `DYNPROMPT` — a `comfy_execution.graph.DynamicPrompt`; used with Node Expansion

### JS extensions — `app.registerExtension` hooks

The frontend extension lives under `WEB_DIRECTORY`. Every file is auto-loaded; each should call `app.registerExtension({ name, ...hooks })` with a globally unique `name`.

| Hook | Args | Fires | Use it for |
|------|------|-------|------------|
| `init` | — | After graph object created, before nodes register | Hijack LiteGraph internals |
| `setup` | — | End of startup | Global listeners, menu items |
| `addCustomNodeDefs` | defs | Startup | Register synthetic node defs |
| `getCustomWidgets` | — | Startup | Supply named widget factories |
| `beforeRegisterNodeDef` | `nodeType, nodeData, app` | Once per node class | **Most common hook** — patch the class prototype before instantiation |
| `registerCustomNodes` | — | Startup | Programmatic node registration |
| `beforeConfigureGraph` / `afterConfigureGraph` | — | Around graph load | Pre/post workflow-load hooks |
| `nodeCreated` | `node` | Per instance created | Modify one node after it's on the canvas |
| `loadedGraphNode` | node, app | Per node loaded from JSON | React to restored nodes |
| `getCanvasMenuItems(canvas)` / `getNodeMenuItems(node)` | — | On right-click | Add context-menu entries |

When in doubt, search `#invokeExtensions` in the frontend's `app.js` for the current complete list.

### Widget APIs (instance methods on a LiteGraph node)

- **`node.addWidget(type, name, value, callback, options)`** — built-in widget. Types surface as `"INT"`, `"FLOAT"`, `"STRING"`, `"BOOLEAN"`, `"COMBO"`, `"IMAGEUPLOAD"` in `app.widgets` (uppercase keys).
- **`node.addCustomWidget(widget)`** — widget object registered via `getCustomWidgets`.
- **`node.addDOMWidget(name, type, htmlElement, options)`** — embed a raw DOM element inside the node. Options include `serialize: false` (skip value persistence) and `getValue`/`setValue` for custom serialisation. The music-video node uses this for the segment editor.

Each widget exposes `name`, `type` (lowercase), `value` (get/set), `options`, `callback`, `last_y`, and optionally `computeSize`, `draw`, `serialize`.

### Patterns used in this repo (and worth keeping)

- **Hidden-widget trick** — when overriding a declared Python widget with a custom DOM UI, don't remove it. Set `widget.type = "hidden"`, zero its `computeSize`, hide `widget.inputEl` if present, and keep writing to `widget.value` on every UI change. Python still receives the value unchanged; the server doesn't need to know about the UI reshaping.
- **Re-hydrate on `onConfigure`** — `onNodeCreated` fires once at construction with the widget's *default* value. When a saved workflow is loaded, LiteGraph restores widget values and then calls `onConfigure`. Always patch `onConfigure` too if your UI derives state from widget values.
- **`e.stopPropagation()` on `keydown`** inside DOM inputs — otherwise ComfyUI's canvas keybindings intercept the keystrokes and the user can't type.
- **Check the right identifier per hook** — `beforeRegisterNodeDef` receives `nodeData.name`; `nodeCreated` receives `node.comfyClass`. Both match the `NODE_CLASS_MAPPINGS` key.
