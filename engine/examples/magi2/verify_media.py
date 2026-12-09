# SPDX-License-Identifier: Apache-2.0
"""Independently verify a generated Preview MP4 with FFmpeg."""
import argparse
from fractions import Fraction
import json
import re
import subprocess

RATE = 44100


def require(condition, message):
    if not condition:
        raise ValueError(message)


_HEADER = re.compile(r"^#([a-z_]+)\s+(\d+):\s*(.*?)\s*$")


def parse_checksum_streams(text):
    """Parse FFmpeg framecrc / framemd5 timebases and timestamped records."""
    streams, records = {}, {}
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            match = _HEADER.match(line)
            if match:
                name, index, value = match.groups()
                streams.setdefault(int(index), {})[name] = value
            continue
        fields = line.split(",")
        require(len(fields) >= 6, "invalid FFmpeg checksum record")
        index, _dts, pts, duration, size = [int(x.strip()) for x in fields[:5]]
        require(duration > 0 and size > 0, "nonpositive frame or packet extent")
        records.setdefault(index, []).append((pts, duration, size))
    require(len(streams) == 2 and set(streams) == set(records),
            "MP4 must contain exactly two nonempty streams")
    by_type = {}
    for index, meta in streams.items():
        typ = meta.get("media_type")
        require(typ in ("video", "audio") and typ not in by_type,
                "MP4 must contain one video and one audio stream")
        tb = Fraction(meta["tb"])
        require(tb > 0, "invalid stream timebase")
        by_type[typ] = (meta, tb, sorted(records[index], key=lambda p: p[0]))
    require(set(by_type) == {"video", "audio"}, "missing video or audio stream")
    return by_type


def verify_video(track, width, height, frames_expected, seconds, decoded):
    meta, tb, frames = track
    require(meta.get("codec_id") == ("rawvideo" if decoded else "h264"), "unexpected video codec")
    require(meta.get("dimensions") == f"{width}x{height}", "video dimensions mismatch")
    require(len(frames) == frames_expected, f"video frame/packet count {len(frames)} != {frames_expected}")
    for i, (pts, duration, size) in enumerate(frames):
        require(pts * tb == i * seconds / frames_expected,
                f"video timing discontinuity at frame {i}")
        if decoded:
            require(duration * tb == seconds / frames_expected, "unexpected decoded frame duration")
            require(size == width*height*3//2, "unexpected decoded yuv420p frame size")
    return len(frames)


def verify_audio(track, seconds, decoded, tail_allowance=0):
    meta, tb, frames = track
    require(meta.get("codec_id") == ("pcm_f32le" if decoded else "aac"), "unexpected audio codec")
    require(meta.get("sample_rate") == str(RATE) and
            meta.get("channel_layout_name", meta.get("channel_layout")) == "stereo",
            "audio must be 44.1 kHz stereo")
    cursor, preroll = Fraction(0), []
    for pts, duration, size in frames:
        start, length = pts*tb, duration*tb
        if start < 0:
            require(not decoded and start+length <= 0, "negative decoded or overlapping AAC preroll")
            preroll.append((start, length))
            continue
        require(start == cursor, f"audio timing discontinuity at {float(cursor):.9f} seconds")
        samples = length*RATE
        require(samples.denominator == 1, "nonintegral audio sample duration")
        if decoded:
            require(size == samples*2*4, "decoded audio sample extent mismatch")
        cursor += length
    padding = (cursor - seconds) * RATE
    require(0 <= padding <= tail_allowance and padding.denominator == 1,
            f"unexpected audio end {float(cursor):.9f}s for {seconds}s presentation")
    if preroll:
        position = preroll[0][0]
        for start, duration in preroll:
            require(start == position, "AAC preroll discontinuity")
            position += duration
        require(position == 0, "AAC preroll does not end at presentation start")
        count = -preroll[0][0]*RATE
        require(count.denominator == 1, "nonintegral AAC preroll")
    return int(cursor * RATE), int(padding)


def verify(path, ffmpeg, ffprobe, width, height, frames, seconds):
    require(seconds > 0 and frames > 0 and width > 0 and height > 0, "invalid clip dimensions")
    # A remuxer may infer a nominal H.264 packet duration from the bitstream.
    # Use the MP4 track duration and individual presentation timestamps instead.
    probe = subprocess.check_output([ffprobe, "-v", "error", "-show_streams",
                                     "-of", "json", str(path)], text=True, timeout=120)
    for stream in json.loads(probe)["streams"]:
        timebase = Fraction(stream["time_base"])
        require(int(stream["start_pts"]) == 0 and int(stream["duration_ts"]) * timebase == seconds,
                "unexpected MP4 track start or duration")
    common = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
              "-copyts", "-threads", "1", "-i", str(path), "-map", "0"]

    def tracks(args):
        output = subprocess.check_output(common + args, text=True, timeout=120)
        return parse_checksum_streams(output)

    packets = tracks(["-c", "copy", "-f", "framecrc", "-"])
    verify_video(packets["video"], width, height, frames, seconds, False)
    samples, _ = verify_audio(packets["audio"], seconds, False)
    decoded = tracks(["-c:v", "rawvideo", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
                      "-threads:v", "1", "-c:a", "pcm_f32le", "-f", "framemd5", "-"])
    verify_video(decoded["video"], width, height, frames, seconds, True)
    # Some decoders emit the full final AAC-LC block. Permit exactly its
    # discarded tail, only when the container has a shortened final packet.
    _, timebase, audio_packets = packets["audio"]
    last_packet_samples = audio_packets[-1][1] * timebase * RATE
    tail = max(0, 1024 - last_packet_samples)
    decoded_samples, padding = verify_audio(decoded["audio"], seconds, True, tail)
    require(padding in (0, tail), "unexpected partial AAC tail padding")
    return {"frames": frames, "presentation_samples_per_channel": samples,
            "decoded_samples_per_channel": decoded_samples, "aac_padding_per_channel": padding}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--frames", type=int, default=125)
    parser.add_argument("--seconds", type=Fraction, default=Fraction(10))
    args = parser.parse_args()
    print(json.dumps(verify(args.path, args.ffmpeg, args.ffprobe, args.width, args.height, args.frames, args.seconds)))
