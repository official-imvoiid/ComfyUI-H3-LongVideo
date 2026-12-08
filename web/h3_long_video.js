import { app } from "../../scripts/app.js";

// Choosing a count switches the matching loader nodes on and off.
const GROUPS = {
    num_images: ["image_", 9],
    num_videos: ["ref_video_", 3],
    num_audios: ["ref_audio_", 3],
};
const FLAGS = { use_first_frame: "first_frame", use_last_frame: "last_frame" };

function setLoader(node, inputName, on) {
    const index = node.inputs?.findIndex((i) => i.name === inputName);
    if (index === undefined || index < 0) return;
    const source = node.getInputNode(index);
    if (source) source.mode = on ? 0 : 4; // 0 = on, 4 = bypass
}

app.registerExtension({
    name: "H3LongVideo.selectors",
    nodeCreated(node) {
        if (node.comfyClass !== "H3LongVideo") return;
        for (const widget of node.widgets ?? []) {
            if (!(widget.name in GROUPS) && !(widget.name in FLAGS)) continue;
            const original = widget.callback;
            widget.callback = function (value, ...rest) {
                const result = original?.call(this, value, ...rest);
                if (widget.name in GROUPS) {
                    const [prefix, max] = GROUPS[widget.name];
                    for (let i = 1; i <= max; i++) setLoader(node, prefix + i, i <= Math.round(value));
                } else {
                    setLoader(node, FLAGS[widget.name], !!value);
                }
                app.graph.setDirtyCanvas(true, true);
                return result;
            };
        }
    },
});
