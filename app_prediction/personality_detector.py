"""
Personality detection using the trained BiLSTM models in ../models.

Pipeline for a video file:
  1. Validate: require duration >= 15 seconds; trim to 15 seconds when longer
  2. Audio   : decode to PCM via PyAV -> VGGish embeddings -> (15, 128)
  3. Visual  : sample 30 frames -> VGG-Face embeddings (DeepFace) -> (30, 4096)
  4. Score   : predict with both BiLSTM models (normalization is embedded in the
               model graph), then late-fuse with fitted trait-wise weights into a
               single OCEAN result (50/50 average when no weights were fitted).

Usage:
    # Detect personality from a video
    python personality_detector.py --video path/to/video.mp4
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import pickle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(ROOT, "datasets")
FIRST_IMPRESSIONS_DIR = os.path.join(DATASETS_DIR, "first-impressions")

AUDIO_MODEL_PATH = os.path.join(ROOT, "models", "bilstm_audio_tf.keras")
VISUAL_MODEL_PATH = os.path.join(ROOT, "models", "bilstm_visual_tf.keras")
FUSION_WEIGHTS_PATH = os.path.join(ROOT, "models", "fusion_weights.json")

TRAITS = ["neuroticism", "extraversion", "openness", "agreeableness", "conscientiousness"]
JOB_TRAITS = ["Neuroticism", "Extraversion", "Openness", "Agreeableness", "Conscientiousness"]
TOP_N = 3
SIMILARITY_MODE = "centered"
PROFILE_PATH = os.path.join(DATASETS_DIR, "Profile_Weighed_n=50.xlsx")

OCEAN = ["extraversion", "neuroticism", "agreeableness", "conscientiousness", "openness"]
SEQ_LEN = {"audio": 15, "visual": 30}
FEAT_DIM = {"audio": 128, "visual": 4096}
MIN_DURATION_SEC = 15.0
DURATION_EPS = 0.05


def load_fusion_weights(path=FUSION_WEIGHTS_PATH):
    """Return {trait: (audio_weight, visual_weight, bias)} or None if unusable."""
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except (OSError, ValueError, TypeError):
        return None

    weights = data.get("weights", data) if isinstance(data, dict) else None
    if not isinstance(weights, dict):
        return None

    fitted = {}
    for trait in OCEAN:
        coef = weights.get(trait)
        if not isinstance(coef, dict):
            return None
        try:
            fitted[trait] = (
                float(coef["audio"]),
                float(coef["visual"]),
                float(coef.get("bias", 0.0)),
            )
        except (KeyError, TypeError, ValueError):
            return None
    return fitted


def fuse_scores(audio, visual, weights=None):
    """Fuse OCEAN scores with shape (5,) or (n, 5), clipped to [0, 1]."""
    audio = np.asarray(audio, dtype=np.float64)
    visual = np.asarray(visual, dtype=np.float64)
    fused = 0.5 * (audio + visual)
    for i, trait in enumerate(OCEAN):
        coef = weights.get(trait) if weights else None
        if coef is not None:
            fused[..., i] = coef[0] * audio[..., i] + coef[1] * visual[..., i] + coef[2]
    return np.clip(fused, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_audio_waveform(video_path):
    """Decode the first audio stream of a video to mono float32 PCM in [-1, 1]."""
    import av

    container = av.open(video_path)
    chunks, sample_rate = [], None
    try:
        for frame in container.decode(audio=0):
            if sample_rate is None:
                sample_rate = frame.sample_rate
            arr = frame.to_ndarray()
            if arr.dtype.kind in "iu":
                info = np.iinfo(arr.dtype)
                arr = arr.astype(np.float32) / max(1.0, float(info.max))
            else:
                arr = arr.astype(np.float32)
            chunks.append(arr)
    finally:
        container.close()

    if not chunks or sample_rate is None:
        raise ValueError("Video does not contain a decodable audio stream.")

    pcm = np.concatenate(chunks, axis=1 if chunks[0].ndim == 2 else 0)
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=0)
    return pcm.astype(np.float32), int(sample_rate)


_VGGISH = None


def get_vggish():
    """Lazily build the VGGish embedding model (downloads weights on first call)."""
    global _VGGISH
    if _VGGISH is None:
        import torch
        import torchvggish

        with torch.no_grad():
            _VGGISH = torchvggish.vggish()
        _VGGISH.eval()
    return _VGGISH


def extract_audio_features(video_path):
    """Return (15, 128) audio embeddings from a video."""
    import torch
    import torchvggish

    pcm, sr = extract_audio_waveform(video_path)
    model = get_vggish()
    with torch.no_grad():
        examples = torchvggish.waveform_to_examples(pcm, sr, return_tensor=True)
        emb = model(examples).cpu().numpy()
    emb = np.asarray(emb, dtype=np.float32).reshape(-1, FEAT_DIM["audio"])
    return _pad_trim(emb, SEQ_LEN["audio"], FEAT_DIM["audio"])


def vid_to_vec(video_path, output_dir=None, split="trainingData"):
    """Extract 30 face-aware VGG-Face embeddings from a video.

    The video is divided into 30 equal-length intervals. For each interval the
    frames are scanned sequentially and the first frame with a detected face is
    used. If no face is found across the whole interval, the last successfully
    detected face is reused as the interval's representation.

    If ``output_dir`` is set, each representation is also persisted as:
        - image  : ``<output_dir>/ImageData/<split>/<video_id>/frame{i}.jpg``
        - feature: ``<output_dir>/Features/visual/<split>/<video_id>/feature{i}.npy``

    Returns a ``(30, 4096)`` float32 array of embeddings.
    """
    import cv2
    from deepface import DeepFace

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise ValueError("Could not read the video file.")

    interval = max(1, total_frames // SEQ_LEN["visual"])

    embeddings = []
    images = []
    last_vec = None
    last_frame = None

    for slot in range(SEQ_LEN["visual"]):
        slot_start = slot * interval
        slot_end = min(slot_start + interval, total_frames)

        found = False
        for frame_idx in range(slot_start, slot_end):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                continue

            frame = cv2.resize(frame, (480, 240))
            try:
                results = DeepFace.represent(
                    img_path=frame,
                    model_name="VGG-Face",
                    detector_backend="opencv",
                    enforce_detection=True,
                )
                vec = np.asarray(results[0]["embedding"], dtype=np.float32).reshape(-1)
                last_vec = vec
                last_frame = frame
                found = True
                break
            except Exception:
                continue

        if not found:
            if last_vec is None:
                continue
            vec = last_vec
            frame = last_frame
        else:
            vec = last_vec
            frame = last_frame

        embeddings.append(vec)
        images.append(frame)

    cap.release()

    if not embeddings:
        raise ValueError("No face could be detected in the video.")

    arr = np.stack(embeddings, axis=0)

    if output_dir:
        video_id = os.path.splitext(os.path.basename(video_path))[0]
        img_dir = os.path.join(output_dir, "ImageData", split, video_id)
        feat_dir = os.path.join(output_dir, "Features", "visual", split, video_id)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(feat_dir, exist_ok=True)
        for i, (img, feat) in enumerate(zip(images, embeddings)):
            cv2.imwrite(os.path.join(img_dir, f"frame{i}.jpg"), img)
            np.save(os.path.join(feat_dir, f"feature{i}.npy"), feat)

    return _pad_trim(arr, SEQ_LEN["visual"], FEAT_DIM["visual"])


def extract_visual_features(video_path):
    """Return (30, 4096) VGG-Face embeddings sampled from a video."""
    return vid_to_vec(video_path)


def get_video_duration(video_path):
    """Return duration in seconds via ffprobe, falling back to PyAV."""
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nk=1:nw=1",
                video_path,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        value = proc.stdout.strip()
        if value:
            duration = float(value)
            if duration > 0:
                return duration
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
        pass

    try:
        import av

        container = av.open(video_path)
        try:
            if container.duration is not None:
                duration = float(container.duration) / 1_000_000.0
                if duration > 0:
                    return duration
        finally:
            container.close()
    except Exception:
        pass

    raise ValueError("Could not determine video duration.")


def _trim_video(video_path, seconds=MIN_DURATION_SEC):
    """Trim a video to `seconds` and return (trimmed_path, temp_dir)."""
    temp_dir = tempfile.mkdtemp(prefix="aiview_trim_")
    output_path = os.path.join(temp_dir, "trimmed.mp4")
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                video_path,
                "-t",
                str(seconds),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-c:a",
                "aac",
                output_path,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise RuntimeError("ffmpeg not found; required to trim videos.")
    except subprocess.CalledProcessError as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        detail = (exc.stderr or "").strip().splitlines()
        detail = detail[-1] if detail else "unknown ffmpeg error"
        raise ValueError(f"Failed to trim video to {seconds:.0f} seconds: {detail}") from exc
    return output_path, temp_dir


def preprocess_video(video_path):
    """Validate duration, trim to 15 seconds when needed, then extract features."""
    duration = get_video_duration(video_path)
    if duration < MIN_DURATION_SEC - DURATION_EPS:
        raise ValueError(
            f"Video is less than 15 seconds ({duration:.2f}s). Minimum is 15 seconds."
        )

    process_path = video_path
    temp_dir = None
    if duration > MIN_DURATION_SEC + DURATION_EPS:
        process_path, temp_dir = _trim_video(video_path, MIN_DURATION_SEC)

    try:
        audio_feat = extract_audio_features(process_path)
        visual_feat = extract_visual_features(process_path)
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
    return audio_feat, visual_feat


def _pad_trim(arr, seq_len, feat_dim):
    if len(arr) >= seq_len:
        return arr[:seq_len]
    pad = np.zeros((seq_len - len(arr), feat_dim), dtype=np.float32)
    return np.concatenate([arr, pad], axis=0)


def cosine_similarity_matrix(job_matrix, person_vector, center=False):
    job_matrix = np.asarray(job_matrix, dtype=np.float64)
    person_vector = np.asarray(person_vector, dtype=np.float64)
    if center:
        job_matrix = job_matrix - 50.0
        person_vector = person_vector - 50.0
    denominator = np.linalg.norm(job_matrix, axis=1) * np.linalg.norm(person_vector)
    return np.divide(
        job_matrix @ person_vector,
        denominator,
        out=np.full(len(job_matrix), np.nan, dtype=np.float64),
        where=denominator > 0,
    )

def read_ods_rows(path):
    ODF_TABLE_NS = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"

    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("content.xml"))
    table = root.find(f".//{ODF_TABLE_NS}table")
    if table is None:
        raise ValueError(f"No table found in {path}")
    rows = []
    for row in table.findall(f"{ODF_TABLE_NS}table-row"):
        repeat_row = int(row.attrib.get(f"{ODF_TABLE_NS}number-rows-repeated", "1"))
        values = []
        for cell in row.findall(f"{ODF_TABLE_NS}table-cell"):
            repeat_col = int(cell.attrib.get(f"{ODF_TABLE_NS}number-columns-repeated", "1"))
            text = "".join(cell.itertext()).strip()
            values.extend([text] * repeat_col)
        rows.extend([values] * min(repeat_row, 1000))
    return rows

# ---------------------------------------------------------------------------
# Model loading & prediction
# ---------------------------------------------------------------------------

def _prepare_tensorflow():
    """Set up TensorFlow/Keras for loading the trained models.

    The TF 2.21 pip wheel bundles its own CUDA libraries, so no manual
    preload is needed. (Preloading the venv's nvidia libs via ctypes as in
    bilstm_train_tf.ipynb interposes NVBLAS and can segfault this process.)
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    try:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    except Exception:
        tf.keras.mixed_precision.set_global_policy("float32")
    tf.keras.utils.set_random_seed(42)
    return tf


class PersonalityPredictor:
    def __init__(
        self,
        audio_model_path=AUDIO_MODEL_PATH,
        visual_model_path=VISUAL_MODEL_PATH,
        fusion_weights_path=FUSION_WEIGHTS_PATH,
        use_fusion_weights=True,
    ):
        tf = _prepare_tensorflow()
        print(f"loading audio BiLSTM model: {audio_model_path}")
        self.audio_model = tf.keras.models.load_model(audio_model_path)
        print(f"loading visual BiLSTM model: {visual_model_path}")
        self.visual_model = tf.keras.models.load_model(visual_model_path)
        self.fusion_weights = load_fusion_weights(fusion_weights_path) if use_fusion_weights else None
        self.fusion_weights_path = fusion_weights_path
        self.use_fusion_weights = use_fusion_weights
        if self.fusion_weights:
            print(f"using fitted trait-wise fusion weights: {fusion_weights_path}")
        elif use_fusion_weights:
            print(f"no valid fusion weights loaded; using 0.5/0.5 average: {fusion_weights_path}")
        else:
            print("fusion weights disabled; using 0.5/0.5 average")

    @staticmethod
    def _predict(model, features):
        x = features[None, ...].astype(np.float32)
        return model.predict(x, verbose=0)[0]

    def predict(self, video_path):
        print("preprocessing video ...")
        audio_feat, visual_feat = preprocess_video(video_path)

        print("predicting audio")
        audio = self._predict(self.audio_model, audio_feat)
        print("predicting visual")
        visual = self._predict(self.visual_model, visual_feat)
        fused = fuse_scores(audio, visual, self.fusion_weights)
        print("completed")
        return {
            "audio": {t: float(s) for t, s in zip(OCEAN, audio)},
            "visual": {t: float(s) for t, s in zip(OCEAN, visual)},
            "fused": {t: float(s) for t, s in zip(OCEAN, fused)},
        }

    @staticmethod
    def load_occupation_profiles(profile_path=PROFILE_PATH):
        rows = read_ods_rows(profile_path)
        header_idx = next(i for i, row in enumerate(rows) if "ISCO_4d_name" in row)
        header = rows[header_idx]
        data_rows = [row for row in rows[header_idx + 1:] if any(value for value in row)]
        valid_rows = [row[:7] for row in data_rows if len(row) >= 7 and all(row[i] != "" for i in range(7))]

        occupation_profiles = pd.DataFrame(valid_rows, columns=header[:7])
        for column in JOB_TRAITS + ["N"]:
            occupation_profiles[column] = pd.to_numeric(occupation_profiles[column], errors="coerce")
        occupation_profiles = occupation_profiles.dropna(subset=JOB_TRAITS + ["N"]).reset_index(drop=True)
        occupation_profiles["N"] = occupation_profiles["N"].astype(int)

        assert len(occupation_profiles) == 263, f"expected 263 occupations, got {len(occupation_profiles)}"
        assert list(occupation_profiles.columns[:6]) == ["ISCO_4d_name"] + JOB_TRAITS

        return occupation_profiles

    @staticmethod
    def load_training_stats(path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Annotation file not found: {path}")
        with open(path, "rb") as handle:
            raw = pickle.load(handle, encoding="latin1")
        missing = [trait for trait in TRAITS if trait not in raw]
        if missing:
            raise KeyError(f"annotation file is missing traits: {missing}")
        stats = {}
        for trait in TRAITS:
            values = np.asarray(list(raw[trait].values()), dtype=np.float64)
            if values.size < 2 or np.std(values) == 0:
                raise ValueError(f"invalid reference distribution for {trait}")
            stats[trait] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
        return stats, str(path)

    @staticmethod
    def ocean_to_t_score(ocean_scores, stats):
        scores = ocean_scores
        records = []
        for trait in TRAITS:
            mean = float(stats[trait]["mean"])
            std = float(stats[trait]["std"])
            if not np.isfinite(std) or abs(std) < 1e-12:
                raise ValueError(f"invalid sigma for {trait}")
            z = (scores[trait] - mean) / std
            t = (z * 10.0) + 50.0
            records.append({"trait": trait, "score": scores[trait], "mu": mean, "sigma": std, "z_score": z, "t_score": t})
        return pd.DataFrame(records).set_index("trait").loc[TRAITS]

    @staticmethod
    def recommend_jobs(ocean_scores, profiles, stats, top_n=TOP_N, mode=SIMILARITY_MODE):
        if mode not in {"eq4", "centered"}:
            raise ValueError("mode must be 'eq4' or 'centered'")
        if not 1 <= top_n <= len(profiles):
            raise ValueError(f"top_n must be between 1 and {len(profiles)}")
        profile_table = PersonalityPredictor.ocean_to_t_score(ocean_scores, stats)
        person_vector = profile_table.loc[TRAITS, "t_score"].to_numpy(dtype=np.float64)
        job_matrix = profiles.loc[:, JOB_TRAITS].to_numpy(dtype=np.float64)
        scored = profiles.copy()
        scored["similarity_eq4"] = cosine_similarity_matrix(job_matrix, person_vector, center=False)
        scored["similarity_centered"] = cosine_similarity_matrix(job_matrix, person_vector, center=True)
        sort_column = "similarity_centered" if mode == "centered" else "similarity_eq4"
        scored = scored.sort_values(sort_column, ascending=False, na_position="last").reset_index(drop=True)
        scored.insert(0, "rank", np.arange(1, len(scored) + 1))
        return scored.head(top_n).copy(), scored, profile_table

_PREDICTOR = None


def get_predictor():
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = PersonalityPredictor()
    return _PREDICTOR


def warmup():
    """Pre-load Keras models and VGGish weights (first run downloads them)."""
    predictor = get_predictor()
    get_vggish()
    return predictor


def main(argv=None):
    argv = sys.argv if argv is None else argv
    if "--video" in argv:
        video = argv[argv.index("--video") + 1]
    else:
        print(__doc__)
        return 2

    if not os.path.exists(video):
        print(f"Error: video not found: {video}")
        return 1

    predictor = warmup()
    try:
        result = predictor.predict(video)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1
    header = f"{'trait':<18}" + "".join(f"{m:>9}" for m in ("audio", "visual", "fused"))
    print("\n" + header)
    print("-" * len(header))
    for t in OCEAN:
        def pct(d):
            return f"{d[t] * 100:6.1f}%"
        print(f"{t:<18}" + "".join(f"{pct(d):>9}" for d in
                                   (result["audio"], result["visual"], result["fused"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())