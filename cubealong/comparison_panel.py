"""Compare sticker layouts in one display-only grip, even when a tracker pauses."""

import numpy as np

from .estimation import sticker_map
from .geometry import COLORS, SLICES
from .model_view import CAMERA, LABELS, PANEL, PLAYER, PRESENTATION, render
from .vision import FACES

TEXT, MUTED = "#F3F6FA", "#A8B6CA"
MINT, AMBER, BLUE = "#64E4C5", "#FFC174", "#95C3FF"


def comparison_basis(rotation, camera):
    return (CAMERA if camera else PRESENTATION @ PLAYER) @ rotation


def grip_label(view, ms):
    if view.seen is None:
        return "Show two centers"
    if ms-view.seen > 300:
        return "Grip lost · holding last angle"
    if view.seen != ms or view.partial:
        return "Partial grip · show two centers"
    return "Following your grip"


def layer_log(layer):
    return dict(move=layer[0], degrees=round(90*layer[1])) if layer else None


class ComparisonPanel:
    def __init__(self, root):
        import tkinter as tk

        width = max(448, min(656, root.winfo_screenwidth()-860))
        half = width//2
        self.size = min(296, half-12)
        self.x = (half//2, half+half//2)
        self.canvas = c = tk.Canvas(root, width=width, height=608, bg=PANEL, highlightthickness=0)
        c.grid(row=0, column=1, padx=(0, 12))
        self.camera = self.guesses = False
        self.buttons = []
        for i, label in enumerate(("Your view", "Camera view", "Show guesses")):
            button = tk.Button(c, text=label, command=lambda i=i: self.select(i),
                               font=("DejaVu Sans", 10, "bold"), takefocus=False,
                               borderwidth=0, highlightthickness=0)
            c.create_window((i+.5)*width/3, 31, width=width//3-12, height=36, window=button)
            self.buttons.append(button)
        self.grip = self.text(half, 78, "", 12)
        c.create_line(half, 110, half, 479, fill="#35445D")
        self.images, self.notes, self.details = [], [], []
        for x, title, color in zip(self.x, ("Original", "Experimental"), (BLUE, MINT)):
            self.text(x, 122, title, 16, color)
            self.images.append(c.create_image(x, 286))
            self.notes.append(self.text(x, 446, "", 12))
            self.details.append(self.text(x, 472, "", 10, MUTED))
        c.create_line(18, 496, width-18, 496, fill="#35445D")
        self.summary = self.text(half, 525, "", 13)
        self.help = c.create_text(half, 571, width=width-28, font=("DejaVu Sans", 11),
                                  justify="center", fill=MUTED)
        self.reset()

    def text(self, x, y, text, size, color=TEXT):
        return self.canvas.create_text(x, y, text=text, fill=color, font=("DejaVu Sans", size, "bold"))

    def select(self, index):
        if index == 2:
            self.guesses = not self.guesses
        else:
            self.camera = bool(index)
        for i, button in enumerate(self.buttons):
            active = self.guesses if i == 2 else i == self.camera
            button.configure(bg=(AMBER if i == 2 else MINT) if active else "#26354B",
                             fg="#0B101B" if active else TEXT)
        self.buttons[2].configure(text="Hide guesses" if self.guesses else "Show guesses")

    def reset(self, waiting=False):
        self.photos = [None, None]
        self.keys = [None, None]
        self.guesses = False
        self.select(int(self.camera))
        for button in self.buttons:
            button.configure(state="normal" if waiting else "disabled", disabledforeground=button["fg"])
        c = self.canvas
        c.delete("waiting")
        c.delete("centers")
        c.itemconfigure(self.grip, text="Show two centers" if waiting else "Same camera · shared viewing angle",
                        fill=TEXT)
        for i, x in enumerate(self.x):
            c.itemconfigure(self.images[i], image="")
            c.itemconfigure(self.notes[i], text=("Move tracker", "Layout tracker")[i], fill=MUTED)
            c.itemconfigure(self.details[i], text="")
            c.create_text(x, 286, text="Finding grip" if waiting else "Waiting for scan", tags="waiting",
                          font=("DejaVu Sans", 12), fill=MUTED)
        c.itemconfigure(self.summary, text="Compare the two cubes", fill=TEXT)
        c.itemconfigure(self.help, text="The original tracker names turns. The experiment checks sticker layouts "
                                      "and can recover across missed turns.")

    def update(self, original, experiment, ms, sample, *, original_layer=None, recording=False):
        from PIL import ImageTk

        c, view = self.canvas, experiment.view
        current = view.seen == ms and not view.partial
        c.itemconfigure(self.grip, text=grip_label(view, ms), fill=TEXT if current else AMBER)
        if view.rotation is None:
            return
        c.delete("waiting")
        basis = comparison_basis(view.rotation, self.camera)
        search = experiment.search
        left = original.estimate if self.guesses else original.state
        right = search.states[0] if self.guesses else experiment.preview.state
        info = sample["comparison"]
        disputed = info["disputed"] and not self.guesses
        layer = None if self.guesses or disputed else experiment.layer
        if self.guesses or not original.locked or sample["decision"] == "rescan" or ms-view.seen > 180:
            original_layer = None
        held = info["stale"] or ms-view.seen > 300
        if recording:
            info["display"] = dict(
                guesses=self.guesses, camera=self.camera, muted=disputed,
                original_layer=layer_log(original_layer), experimental_layer=layer_log(layer),
                original="".join(FACES[x] for x in left),
                experimental="".join(FACES[x] for x in right),
                rotation=view.rotation.round(5).tolist(), held=held,
                differences=int(np.count_nonzero(left != right)))
        for i, state in enumerate((left, right)):
            twist = layer if i else original_layer
            dim = (i == 1 and held) or ms-view.seen > 300
            muted = i == 1 and disputed
            key = (basis.tobytes(), state.tobytes(), twist, dim, muted)
            if key == self.keys[i]:
                continue
            self.keys[i] = key
            if i and key == self.keys[0]:
                self.photos[i] = self.photos[0]
            else:
                picture = render(sticker_map(state), basis, *(twist or ()), size=self.size)
                if muted:
                    picture = picture.convert("L").convert("RGB")
                if dim:
                    from PIL import ImageEnhance
                    picture = ImageEnhance.Brightness(picture).enhance(.55)
                self.photos[i] = ImageTk.PhotoImage(picture)
            c.itemconfigure(self.images[i], image=self.photos[i])

        ready = sample["decision"] == "ready" and original.locked
        first = ("Needs rescan" if sample["decision"] == "rescan" else
                 "Finding grip" if not original.locked else
                 "Checking" if not ready else "Tracking")
        if original_layer:
            first, ready = "Layer in motion", False
        second = {"lost": "View lost", "partial": "Partial view", "checking": "Checking",
                  "consistent": "Visible colors fit"}[info["status"]]
        verified = info["status"] == "consistent" and not info["tentative"]
        if self.guesses:
            first = second = "Current guess"
        elif layer:
            second = "Slice in motion" if layer[0][0] in SLICES else "Layer in motion"
        elif disputed:
            second = "Layout lost"
        elif held:
            second = "Holding preview" if info["tentative"] else "Holding layout"
        elif info["tentative"]:
            second = "Tentative layout"
        elif (verified and experiment.last_update is not None and ms-experiment.last_update < 400):
            second = "Layout updated"
        for i, (label, clear) in enumerate(((first, ready), (second, verified and not held and not layer))):
            good = clear and current and not self.guesses
            c.itemconfigure(self.notes[i], text=label, fill=MINT if good else AMBER)
        c.itemconfigure(self.details[0], text=f"{len(original.moves)} turns logged")
        c.itemconfigure(self.details[1], text=f"{info['preview_changes']} layout changes")
        count = int(np.count_nonzero(left != right))
        summary = f"{count} stickers differ" if count else "Both layouts match"
        if self.guesses:
            summary = "Guesses · " + summary
        elif disputed:
            summary = "Visible colors disagree"
        elif layer or original_layer:
            summary = "Checking the turn"
        c.itemconfigure(self.summary, text=summary, fill=AMBER if self.guesses or disputed or count else TEXT)
        c.delete("centers")
        if self.guesses:
            hint = "Guesses can change. They never count as turns."
        elif disputed:
            hint = "The right cube is uncertain. Hold the layers still and tilt to show another side."
        elif not current or held:
            hint = "Show two centers to compare the layouts in your current grip."
        elif layer or info["tentative"]:
            hint = "The right cube is an estimate. Hold still briefly to check the colors."
        elif not view.centers():
            hint = "Both cubes use the same angle. Compare their colors with yours."
        else:
            hint = ""
            centers = view.centers()
            for i, key in enumerate("UFR"):
                x = (i+.5)*int(c["width"])/3
                color = "#%02x%02x%02x" % COLORS[centers[key]]
                c.create_oval(x-8, 552, x+8, 568, fill=color, outline="", tags="centers")
                c.create_text(x, 585, text="Your "+LABELS[key].lower(), fill=TEXT,
                              font=("DejaVu Sans", 10), tags="centers")
        c.itemconfigure(self.help, text=hint)
