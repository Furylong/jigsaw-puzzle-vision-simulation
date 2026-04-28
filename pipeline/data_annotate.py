import json
import re
from datetime import datetime
from pathlib import Path

import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_repo_path(path: Path | str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def list_jpg_images(image_dir: Path):
    files = []
    for pat in ("*.jpg", "*.jpeg", "*.JPG", "*.JPEG"):
        files.extend(list(image_dir.glob(pat)))
    if not files:
        raise FileNotFoundError(f"No .jpg images found in: {image_dir}")

    # De-duplicate (important on Windows where glob can be case-insensitive)
    # and keep a natural sort order like piece_2 before piece_10.
    uniq = {}
    for p in files:
        k = str(p.resolve()).lower()
        if k not in uniq:
            uniq[k] = p

    def natural_key(p: Path):
        s = p.stem.lower()
        parts = re.split(r"(\d+)", s)
        out = []
        for t in parts:
            if t.isdigit():
                out.append(int(t))
            else:
                out.append(t)
        return out, p.suffix.lower()

    return sorted(uniq.values(), key=natural_key)


def ensure_ccw(contour_xy: np.ndarray) -> np.ndarray:
    c = np.asarray(contour_xy, dtype=np.float64)
    x = c[:, 0]
    y = c[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return c if area2 > 0.0 else c[::-1].copy()


def preprocess_to_contour(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    img = cv.imread(str(image_path), cv.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    _, th = cv.threshold(blur, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    m1 = th
    m2 = cv.bitwise_not(th)
    fg1 = gray[m1 == 255]
    fg2 = gray[m2 == 255]
    mean1 = float(fg1.mean()) if fg1.size else 255.0
    mean2 = float(fg2.mean()) if fg2.size else 255.0
    mask = m2 if mean2 < mean1 else m1
    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, k, iterations=1)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, k, iterations=1)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError(f"No contour found: {image_path}")
    c = max(contours, key=cv.contourArea)
    contour = c[:, 0, :].astype(np.float64)
    contour = ensure_ccw(contour)
    return img, contour


def nearest_contour_idx(contour: np.ndarray, x: float, y: float) -> int:
    p = np.array([x, y], dtype=np.float64)
    d2 = np.sum((contour - p[None, :]) ** 2, axis=1)
    return int(np.argmin(d2))


class CornerAnnotator:
    def __init__(
        self,
        image_dir: Path,
        output_json: Path,
        contour_cache_dir: Path,
        point_size: float = 3.0,
        max_images: int | None = None,
    ):
        self.image_dir = image_dir
        self.output_json = output_json
        self.contour_cache_dir = contour_cache_dir
        self.point_size = float(point_size)
        all_images = list_jpg_images(image_dir)
        if max_images is not None and int(max_images) > 0:
            self.images = all_images[: int(max_images)]
        else:
            self.images = all_images
        if not self.images:
            raise RuntimeError("No images selected for annotation.")
        self.contour_cache_dir.mkdir(parents=True, exist_ok=True)

        self.records_by_path = self._load_existing_records(output_json)
        self.idx = 0
        self.current_img = None
        self.current_contour = None
        self.current_selected: list[int] = []
        self.msg = ""
        self.cursor_x = None
        self.cursor_y = None
        self.zoom_radius_px = 110.0
        self.min_zoom_radius_px = 24.0
        self.max_zoom_radius_px = 520.0
        self.default_xlim = None
        self.default_ylim = None
        self.view_xlim = None
        self.view_ylim = None
        self.need_reset_view = True

        self.fig, self.ax = plt.subplots(1, 1, figsize=(10, 8))
        self.status_artist = self.fig.text(0.01, 0.01, "", fontsize=9)
        self.ax_zoom = inset_axes(self.ax, width="30%", height="30%", loc="upper right", borderpad=1.0)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self._load_sample(self.idx)
        self._draw()

    @staticmethod
    def _now():
        return datetime.now().isoformat(timespec="seconds")

    @staticmethod
    def _record_path(path: Path) -> str:
        resolved = path.resolve()
        try:
            return resolved.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return str(resolved)

    def _image_key(self, image_path: Path) -> str:
        return str(image_path.resolve())

    def _cache_path(self, image_path: Path) -> Path:
        return self.contour_cache_dir / f"{image_path.stem}_contour.npz"

    def _load_existing_records(self, path: Path) -> dict:
        if not path.exists():
            return {}
        with open(path, "r", encoding="utf-8-sig") as f:
            payload = json.load(f)
        out = {}
        for item in payload.get("items", []):
            k = str(Path(item["image_path"]).resolve()) if Path(item["image_path"]).exists() else item["image_path"]
            out[k] = item
        return out

    def _save_all_records(self):
        items = []
        for img_path in self.images:
            key = self._image_key(img_path)
            if key in self.records_by_path:
                items.append(self.records_by_path[key])
        payload = {
            "meta": {
                "version": "1.0",
                "created_at": self._now(),
                "image_dir": self._record_path(self.image_dir),
                "num_images": len(self.images),
                "num_annotated": len(items),
            },
            "items": items,
        }
        self.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def _load_sample(self, index: int):
        image_path = self.images[index]
        cache_path = self._cache_path(image_path)

        if cache_path.exists():
            data = np.load(str(cache_path))
            img = cv.imread(str(image_path), cv.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"Failed to read image: {image_path}")
            contour = data["contour"].astype(np.float64)
        else:
            img, contour = preprocess_to_contour(image_path)
            np.savez_compressed(str(cache_path), contour=contour.astype(np.float32))

        self.current_img = img
        self.current_contour = contour

        key = self._image_key(image_path)
        if key in self.records_by_path:
            saved_idx = self.records_by_path[key].get("corner_indices_gt", [])
            saved_idx = [int(i) for i in saved_idx]
            saved_idx = [i for i in saved_idx if 0 <= i < len(contour)]
            self.current_selected = saved_idx[:4]
        else:
            self.current_selected = []

        self._reset_view_state()

    def _reset_view_state(self):
        c = self.current_contour
        mn = np.min(c, axis=0)
        mx = np.max(c, axis=0)
        span = np.maximum(mx - mn, 1.0)
        margin = 0.10 * float(max(span[0], span[1])) + 16.0
        self.default_xlim = (float(mn[0] - margin), float(mx[0] + margin))
        # Image coordinates: y grows downward, so keep inverted ylim.
        self.default_ylim = (float(mx[1] + margin), float(mn[1] - margin))
        self.view_xlim = self.default_xlim
        self.view_ylim = self.default_ylim
        ctr = np.mean(c, axis=0)
        self.cursor_x = float(ctr[0])
        self.cursor_y = float(ctr[1])
        self.need_reset_view = True

    def _zoom_main_view(self, x: float | None, y: float | None, scale: float):
        if self.view_xlim is None or self.view_ylim is None:
            return
        x0, x1 = self.view_xlim
        y0, y1 = self.view_ylim
        cx = float(0.5 * (x0 + x1) if x is None else x)
        cy = float(0.5 * (y0 + y1) if y is None else y)
        half_w = 0.5 * abs(float(x1 - x0)) * float(scale)
        half_h = 0.5 * abs(float(y1 - y0)) * float(scale)
        self.view_xlim = (cx - half_w, cx + half_w)
        if y0 > y1:
            self.view_ylim = (cy + half_h, cy - half_h)
        else:
            self.view_ylim = (cy - half_h, cy + half_h)

    def _draw_zoom_panel(self):
        if self.ax_zoom is None:
            return
        self.ax_zoom.clear()
        img_rgb = cv.cvtColor(self.current_img, cv.COLOR_BGR2RGB)
        c = self.current_contour
        self.ax_zoom.imshow(img_rgb)
        self.ax_zoom.plot(c[:, 0], c[:, 1], color="deepskyblue", lw=1.0, alpha=0.9)

        if self.cursor_x is None or self.cursor_y is None:
            ctr = np.mean(c, axis=0)
            cx, cy = float(ctr[0]), float(ctr[1])
        else:
            cx, cy = float(self.cursor_x), float(self.cursor_y)

        nid = nearest_contour_idx(c, cx, cy)
        px, py = c[nid]
        self.ax_zoom.scatter([px], [py], s=55, c="lime", edgecolors="black", linewidths=1.0, zorder=6)

        if self.current_selected:
            ids = [int(i) for i in self.current_selected]
            pts = c[np.asarray(ids, dtype=np.int32)]
            self.ax_zoom.scatter(pts[:, 0], pts[:, 1], s=85, c="yellow", edgecolors="black", linewidths=1.0, zorder=7)
            for k, (x, y) in enumerate(pts):
                self.ax_zoom.text(float(x) + 3, float(y) - 3, f"{k}", color="red", fontsize=9, weight="bold")

        r = float(self.zoom_radius_px)
        self.ax_zoom.set_xlim(cx - r, cx + r)
        self.ax_zoom.set_ylim(cy + r, cy - r)
        self.ax_zoom.set_title(f"Local Zoom (r={int(round(r))} px)")
        self.ax_zoom.axis("off")

    def _save_current_record(self):
        image_path = self.images[self.idx]
        if len(self.current_selected) != 4:
            return
        ids = sorted(list({int(i) for i in self.current_selected}))
        if len(ids) != 4:
            return
        contour = self.current_contour
        points = contour[np.asarray(ids, dtype=np.int32)]
        rec = {
            "image_path": self._record_path(image_path),
            "contour_cache_path": self._record_path(self._cache_path(image_path)),
            "num_contour_points": int(len(contour)),
            "corner_indices_gt": [int(i) for i in ids],
            "corner_points_xy_gt": [[float(x), float(y)] for x, y in points],
            "updated_at": self._now(),
        }
        self.records_by_path[self._image_key(image_path)] = rec

    def _progress_text(self):
        done = 0
        for img_path in self.images:
            k = self._image_key(img_path)
            if k in self.records_by_path and len(self.records_by_path[k].get("corner_indices_gt", [])) == 4:
                done += 1
        return f"{done}/{len(self.images)}"

    def _draw(self):
        xlim = self.view_xlim
        ylim = self.view_ylim

        self.ax.clear()
        img_rgb = cv.cvtColor(self.current_img, cv.COLOR_BGR2RGB)
        self.ax.imshow(img_rgb)
        c = self.current_contour
        self.ax.plot(c[:, 0], c[:, 1], color="deepskyblue", lw=1.0, alpha=0.9)
        self.ax.scatter(c[:, 0], c[:, 1], s=self.point_size, c="cyan", alpha=0.45)

        if self.current_selected:
            ids = [int(i) for i in self.current_selected]
            pts = c[np.asarray(ids, dtype=np.int32)]
            self.ax.scatter(pts[:, 0], pts[:, 1], s=130, c="yellow", edgecolors="black", linewidths=1.4, zorder=5)
            for k, (x, y) in enumerate(pts):
                self.ax.text(float(x) + 5, float(y) - 5, f"{k}", color="red", fontsize=12, weight="bold")

        image_name = self.images[self.idx].name
        title = (
            f"[{self.idx + 1}/{len(self.images)}] {image_name} | "
            f"selected={len(self.current_selected)}/4 | done={self._progress_text()}"
        )
        self.ax.set_title(title)
        if self.need_reset_view or xlim is None or ylim is None:
            self.ax.set_xlim(self.default_xlim)
            self.ax.set_ylim(self.default_ylim)
            self.need_reset_view = False
        else:
            self.ax.set_xlim(xlim)
            self.ax.set_ylim(ylim)
        self.view_xlim = self.ax.get_xlim()
        self.view_ylim = self.ax.get_ylim()
        self.ax.axis("off")

        help_text = (
            "L-click: pick nearest contour point | R-click/u: undo | c: clear | "
            "n: next | p: prev | s: save | q: save+quit | wheel/+/ -: zoom | [ ]: local zoom | r: reset view"
        )
        self.status_artist.set_text(help_text + (f" | msg: {self.msg}" if self.msg else ""))
        self._draw_zoom_panel()
        self.fig.canvas.draw_idle()

    def on_click(self, event):
        if event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        self.cursor_x = float(event.xdata)
        self.cursor_y = float(event.ydata)
        if event.button == 1:
            if len(self.current_selected) >= 4:
                self.msg = "Already selected 4 points. Use 'u' or 'c'."
            else:
                idx = nearest_contour_idx(self.current_contour, float(event.xdata), float(event.ydata))
                if idx in self.current_selected:
                    self.msg = "Point already selected."
                else:
                    self.current_selected.append(int(idx))
                    self.msg = f"Added idx={idx}."
        elif event.button == 3:
            if self.current_selected:
                popped = self.current_selected.pop()
                self.msg = f"Undo idx={popped}."
            else:
                self.msg = "Nothing to undo."
        self._draw()

    def on_scroll(self, event):
        if event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        self.cursor_x = float(event.xdata)
        self.cursor_y = float(event.ydata)
        if event.button == "up":
            self._zoom_main_view(self.cursor_x, self.cursor_y, 0.85)
        elif event.button == "down":
            self._zoom_main_view(self.cursor_x, self.cursor_y, 1.0 / 0.85)
        self._draw()

    def on_motion(self, event):
        if event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        self.cursor_x = float(event.xdata)
        self.cursor_y = float(event.ydata)
        self._draw_zoom_panel()
        self.fig.canvas.draw_idle()

    def on_key(self, event):
        key = (event.key or "").lower()
        if key == "u":
            if self.current_selected:
                self.current_selected.pop()
                self.msg = "Undo."
            else:
                self.msg = "Nothing to undo."
            self._draw()
            return
        if key == "c":
            self.current_selected = []
            self.msg = "Cleared current selection."
            self._draw()
            return
        if key == "s":
            self._save_current_record()
            self._save_all_records()
            self.msg = f"Saved to {self.output_json.name}."
            self._draw()
            return
        if key == "n":
            if len(self.current_selected) == 4:
                self._save_current_record()
            else:
                self.msg = "Need 4 points before next."
                self._draw()
                return
            self.idx = min(self.idx + 1, len(self.images) - 1)
            self._load_sample(self.idx)
            self.msg = "Next image."
            self._draw()
            return
        if key == "p":
            if len(self.current_selected) == 4:
                self._save_current_record()
            self.idx = max(self.idx - 1, 0)
            self._load_sample(self.idx)
            self.msg = "Previous image."
            self._draw()
            return
        if key == "q":
            if len(self.current_selected) == 4:
                self._save_current_record()
            self._save_all_records()
            plt.close(self.fig)
            return
        if key in ("+", "="):
            self._zoom_main_view(self.cursor_x, self.cursor_y, 0.85)
            self.msg = "Zoom in."
            self._draw()
            return
        if key in ("-", "_"):
            self._zoom_main_view(self.cursor_x, self.cursor_y, 1.0 / 0.85)
            self.msg = "Zoom out."
            self._draw()
            return
        if key == "[":
            self.zoom_radius_px = max(self.min_zoom_radius_px, self.zoom_radius_px * 0.85)
            self.msg = f"Local zoom in (r={int(round(self.zoom_radius_px))})."
            self._draw()
            return
        if key == "]":
            self.zoom_radius_px = min(self.max_zoom_radius_px, self.zoom_radius_px * (1.0 / 0.85))
            self.msg = f"Local zoom out (r={int(round(self.zoom_radius_px))})."
            self._draw()
            return
        if key == "r":
            self.view_xlim = self.default_xlim
            self.view_ylim = self.default_ylim
            self.need_reset_view = False
            self.msg = "View reset."
            self._draw()
            return

    def run(self):
        plt.show()
        self._save_all_records()


def main():
    # ===== Editable config =====
    IMAGE_DIR = "puzzle_sources/corner_training/puzzle_pieces_training_set"
    OUTPUT_JSON = "puzzle_sources/corner_training/annotations_640.json"
    CONTOUR_CACHE_DIR = "puzzle_sources/corner_training/contour_cache"
    POINT_SIZE = 3.0
    MAX_IMAGES = 640  # Set to None to annotate all images in IMAGE_DIR.
    # ===========================

    annotator = CornerAnnotator(
        image_dir=resolve_repo_path(IMAGE_DIR),
        output_json=resolve_repo_path(OUTPUT_JSON),
        contour_cache_dir=resolve_repo_path(CONTOUR_CACHE_DIR),
        point_size=float(POINT_SIZE),
        max_images=MAX_IMAGES,
    )
    annotator.run()
    print(f"Done. Saved: {resolve_repo_path(OUTPUT_JSON).resolve()}")


if __name__ == "__main__":
    main()
