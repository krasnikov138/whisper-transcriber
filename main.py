import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from faster_whisper import WhisperModel
from faster_whisper.transcribe import Segment

logger = logging.getLogger("transcribe")


def setup_logger(level=logging.INFO):
    logging.basicConfig(
        format="[{asctime}.{msecs:03.0f}] [{levelname}] [{name}]: {message}",
        datefmt="%H:%M:%S",
        style="{",
        level=level,
        stream=sys.stdout,
    )


def _show_progress(current: float, total_duration: float):
    progress = 100 * current / total_duration
    logger.info(f"[{progress:5.1f}%] processed {current:.1f}s / {total_duration:.1f}s")


def _save_segments(segments: Iterable[Segment], out_path: str, duration: float):
    with open(out_path, "w", encoding="utf-8") as f:
        for segment in segments:
            _show_progress(segment.end, duration)
            line = f"[{segment.start:8.2f} - {segment.end:8.2f}] {segment.text.strip()}"
            f.write(line + "\n")


def transcribe_file(audio_path: str, out_path: str):
    logger.info("Start file processing %s", audio_path)

    model = WhisperModel(
        "large-v3",
        device="cuda",
        compute_type="float16",
        download_root="/app/data/model_cache",
    )

    segments, info = model.transcribe(
        audio_path,
        language="ru",
        vad_filter=True,
        beam_size=5,
    )
    logger.info(
        "Detected language %s with probability %s",
        info.language,
        info.language_probability,
    )

    logger.info("save result into file %s", out_path)
    _save_segments(segments, out_path, info.duration)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="speech-to-text processing tool")
    parser.add_argument("--audio-file", required=True, help="Input audio file")
    parser.add_argument("--output", default=None, help="Output transcribition file")
    parser.add_argument(
        "--log-level",
        choices=["debug", "info", "warning"],
        default="info",
        help="Logging level",
    )

    args = parser.parse_args()

    setup_logger(level=getattr(logging, args.log_level.upper()))

    if args.output is None:
        out_path = Path(args.audio_file).with_suffix(".txt")
    else:
        out_path = Path(args.output)

    transcribe_file(args.audio_file, str(out_path))
