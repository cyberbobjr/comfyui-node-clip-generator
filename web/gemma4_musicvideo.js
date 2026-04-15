// Dynamic segment editor for Gemma4MusicVideoKeyframes.
// Hides the song_structure multiline widget and replaces it with a
// row-based UI: per-segment (name, duration, movement) + add/delete buttons.
// On every edit we re-serialize back into song_structure so Python sees
// the same "Name | seconds | movement" format as a plain textarea.

import { app } from "../../scripts/app.js";

// Allowed segment "type" values. Match the categories used by the system
// prompt's CAMERA RULES section (INTRO / INSTRUMENTAL, VERSE, CHORUS, OUTRO).
const SEGMENT_OPTIONS = ["intro", "verse", "chorus", "outro", "instrumental"];

// Map any legacy value (e.g. "Verse 1", "Outro 3", "Bridge") onto a canonical
// option. Anything that doesn't match falls back to the first option.
function normalizeSegmentName(raw) {
    const r = (raw || "").toLowerCase().trim();
    for (const opt of SEGMENT_OPTIONS) {
        if (r.startsWith(opt)) return opt;
    }
    return SEGMENT_OPTIONS[0];
}

const PARSE = (text) =>
    (text || "")
        .split("\n")
        .map((l) => l.trim())
        .filter((l) => l.length > 0)
        .map((l) => {
            const parts = l.split("|").map((p) => p.trim());
            return {
                name: parts[0] || "",
                duration: parts[1] || "",
                movement: parts[2] || "",
            };
        });

const SERIALIZE = (segments) =>
    segments
        .map((s) => `${s.name} | ${s.duration} | ${s.movement}`)
        .join("\n");

app.registerExtension({
    name: "LoRaDaddy.Gemma4MusicVideoKeyframes.SegmentEditor",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "Gemma4MusicVideoKeyframes") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated?.apply(this, arguments);
            buildSegmentUI(this);
            return r;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure?.apply(this, arguments);
            // Widget values are restored by LiteGraph between construction
            // and onConfigure. Reparse so the UI reflects the saved state.
            if (this.__gemma4_reloadSegments) this.__gemma4_reloadSegments();
            return r;
        };
    },
});

function buildSegmentUI(node) {
    const hidden = node.widgets?.find((w) => w.name === "song_structure");
    if (!hidden) return;

    // Hide the underlying multiline textarea but keep it serializing to Python.
    hidden.type = "hidden";
    hidden.computeSize = () => [0, -4];
    if (hidden.inputEl) hidden.inputEl.style.display = "none";

    let segments = PARSE(hidden.value);
    if (segments.length === 0) {
        segments = [
            { name: "Intro", duration: "8", movement: "arms raising" },
        ];
    }

    const root = document.createElement("div");
    root.className = "gemma4-mv-segments";
    const ROOT_PADDING_Y = 15; // top + bottom padding in px
    const ROOT_GAP = 4;       // flex gap in px
    Object.assign(root.style, {
        display: "flex",
        flexDirection: "column",
        gap: ROOT_GAP + "px",
        padding: ROOT_PADDING_Y + "px 2px",
        fontSize: "11px",
        boxSizing: "border-box",
        width: "100%",
        // CRITICAL: empty/padding/gap zones must let clicks pass THROUGH
        // to the LiteGraph canvas below, otherwise the DOM widget's
        // rectangle steals clicks from Python widgets that overlap.
        // Each interactive child re-enables pointer events on itself.
        pointerEvents: "none",
    });

    // Header row
    const header = document.createElement("div");
    Object.assign(header.style, {
        display: "grid",
        gridTemplateColumns: "1fr 52px 2fr 22px",
        gap: "3px",
        opacity: "0.65",
        fontSize: "10px",
        textTransform: "uppercase",
        letterSpacing: "0.03em",
    });
    ["Segment", "Sec", "Movement", ""].forEach((t) => {
        const c = document.createElement("div");
        c.textContent = t;
        header.appendChild(c);
    });
    root.appendChild(header);

    const list = document.createElement("div");
    Object.assign(list.style, {
        display: "flex",
        flexDirection: "column",
        gap: "3px",
    });
    root.appendChild(list);

    const addBtn = document.createElement("button");
    addBtn.type = "button";
    Object.assign(addBtn.style, {
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        height: "26px",
        padding: "0 8px",
        cursor: "pointer",
        background: "var(--comfy-input-bg, #2b2b2b)",
        color: "var(--input-text, #ddd)",
        border: "1px solid var(--border-color, #444)",
        borderRadius: "3px",
        fontSize: "11px",
        lineHeight: "1",
        flexShrink: "0",
        marginTop: "2px",
        fontFamily: "inherit",
        boxSizing: "border-box",
        pointerEvents: "auto", // re-enable clicks (root has pointer-events:none)
    });
    const addBtnLabel = document.createElement("span");
    addBtnLabel.textContent = "+ Add segment";
    addBtn.appendChild(addBtnLabel);
    addBtn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        segments.push({ name: "", duration: "", movement: "" });
        commit();
        render();
        refreshNodeSize();
    });
    root.appendChild(addBtn);

    function commit() {
        hidden.value = SERIALIZE(segments);
        if (node.onWidgetChanged) {
            try {
                node.onWidgetChanged("song_structure", hidden.value, null, hidden);
            } catch (_) {}
        }
    }

    function makeSelect(val, options, onChange) {
        const el = document.createElement("select");
        for (const o of options) {
            const opt = document.createElement("option");
            opt.value = o;
            opt.textContent = o;
            el.appendChild(opt);
        }
        el.value = options.includes(val) ? val : options[0];
        Object.assign(el.style, {
            width: "100%",
            minWidth: "0",
            boxSizing: "border-box",
            padding: "2px 4px",
            background: "var(--comfy-input-bg, #1a1a1a)",
            color: "var(--input-text, #ddd)",
            border: "1px solid var(--border-color, #444)",
            borderRadius: "2px",
            fontSize: "11px",
            fontFamily: "inherit",
            pointerEvents: "auto",
            cursor: "pointer",
        });
        el.addEventListener("change", () => {
            onChange(el.value);
            commit();
        });
        el.addEventListener("keydown", (e) => e.stopPropagation());
        // Stop the click bubbling up so LiteGraph doesn't treat it as a
        // node-drag attempt while the dropdown is opening.
        el.addEventListener("mousedown", (e) => e.stopPropagation());
        return el;
    }

    function makeInput(val, placeholder, onChange, flex = true) {
        const el = document.createElement("input");
        el.type = "text";
        el.value = val;
        el.placeholder = placeholder;
        Object.assign(el.style, {
            width: "100%",
            minWidth: "0",
            boxSizing: "border-box",
            padding: "2px 4px",
            background: "var(--comfy-input-bg, #1a1a1a)",
            color: "var(--input-text, #ddd)",
            border: "1px solid var(--border-color, #444)",
            borderRadius: "2px",
            fontSize: "11px",
            fontFamily: "inherit",
            pointerEvents: "auto", // re-enable clicks (root has pointer-events:none)
        });
        el.addEventListener("input", () => {
            onChange(el.value);
            commit();
        });
        // Stop ComfyUI from swallowing the keyboard when typing
        el.addEventListener("keydown", (e) => e.stopPropagation());
        return el;
    }

    function render() {
        list.innerHTML = "";
        segments.forEach((seg, idx) => {
            const row = document.createElement("div");
            Object.assign(row.style, {
                display: "grid",
                gridTemplateColumns: "1fr 52px 2fr 22px",
                gap: "3px",
                alignItems: "center",
            });
            row.appendChild(
                makeSelect(
                    normalizeSegmentName(seg.name),
                    SEGMENT_OPTIONS,
                    (v) => (seg.name = v)
                )
            );
            row.appendChild(
                makeInput(seg.duration, "8", (v) => (seg.duration = v))
            );
            row.appendChild(
                makeInput(seg.movement, "arms raising", (v) => (seg.movement = v))
            );

            const del = document.createElement("button");
            del.type = "button";
            del.textContent = "×";
            del.title = "Delete segment";
            Object.assign(del.style, {
                padding: "0",
                cursor: "pointer",
                background: "transparent",
                color: "var(--input-text, #ddd)",
                border: "1px solid var(--border-color, #444)",
                borderRadius: "2px",
                fontSize: "14px",
                lineHeight: "18px",
                height: "20px",
                pointerEvents: "auto", // re-enable clicks (root has pointer-events:none)
            });
            del.addEventListener("click", (e) => {
                e.preventDefault();
                e.stopPropagation();
                segments.splice(idx, 1);
                commit();
                render();
                refreshNodeSize();
            });
            row.appendChild(del);

            list.appendChild(row);
        });
    }

    // Sum the real heights of the DOM children (header, list rows, add
    // button), plus flex gaps and padding. This is what scrollHeight should
    // give us but in some ComfyUI layouts it under-reports during transitions,
    // so we compute it manually for reliability.
    function measureRootHeight() {
        let h = ROOT_PADDING_Y * 2;
        const kids = root.children;
        if (kids.length === 0) return h;
        for (const c of kids) {
            h += c.offsetHeight || 0;
        }
        h += (kids.length - 1) * ROOT_GAP;
        return Math.max(60, h);
    }

    node.__gemma4_reloadSegments = () => {
        segments = PARSE(hidden.value);
        render();
        refreshNodeSize();
    };

    render();
    commit();

    const domWidget = node.addDOMWidget("segments_ui", "gemma4_segments", root, {
        serialize: false,
    });

    // addDOMWidget appends to the END of node.widgets. That puts our segments
    // UI below ALL other widgets (extra_direction, prompt_suffix, use_image...),
    // and when the list grows it visually overlaps the multiline textareas
    // above it — stealing their clicks. Reposition it RIGHT AFTER the
    // (hidden) song_structure so it sits where the user mentally expects it,
    // and the rest of the widgets render below us in the correct order.
    const songIdx = node.widgets.findIndex((w) => w.name === "song_structure");
    const domIdx = node.widgets.findIndex((w) => w === domWidget);
    if (songIdx !== -1 && domIdx !== -1 && domIdx !== songIdx + 1) {
        const [w] = node.widgets.splice(domIdx, 1);
        node.widgets.splice(songIdx + 1, 0, w);
    }

    // Report the real DOM height to LiteGraph so widgets that follow
    // (use_image, max_tokens…) are drawn BELOW the DOM area rather than
    // being covered by it and intercepting clicks.
    domWidget.computeSize = function (width) {
        return [width, measureRootHeight()];
    };

    // Event-driven refresh (not ResizeObserver — too racy here). Call after
    // every UI mutation. RAF lets the browser flush layout before we measure.
    function refreshNodeSize() {
        requestAnimationFrame(() => {
            const min = node.computeSize();
            const wantW = Math.max(node.size[0], min[0]);
            const wantH = Math.max(node.size[1], min[1]);
            if (wantW !== node.size[0] || wantH !== node.size[1]) {
                node.size[0] = wantW;
                node.size[1] = wantH;
            }
            if (node.graph && node.graph.setDirtyCanvas) {
                node.graph.setDirtyCanvas(true, true);
            } else if (node.setDirtyCanvas) {
                node.setDirtyCanvas(true, true);
            }
        });
    }

    // Minimum node width so the 4-column grid doesn't squish.
    if (node.size && node.size[0] < 420) node.size[0] = 420;
    refreshNodeSize();
}
