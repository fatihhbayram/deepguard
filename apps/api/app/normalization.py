"""Provider-compatible normalization of validated media (D013).

The uploaded original is a forensic artifact and is never rewritten. When it cannot be
handed to the downstream detector as-is, this module produces a separate derivative in
the canonical shape the NVIDIA Synthetic Video Detector accepts: an MP4 container,
H.264 video, constant frame rate and a broadly decodable pixel format.

Nothing here calls a detector; it only prepares the media a detector could consume, and
since P4-F2 nothing calls *this* on an HTTP request either — transcoding happens in the
worker, beside inference, for the same reason inference does (D020).
"""

import asyncio
import hashlib
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from app.limits import normalization_timeout_seconds
from app.media import (
    MediaMetadata,
    MediaProbeError,
    MediaProbeUnavailable,
    probe_dimensions,
    probe_media,
)

logger = logging.getLogger(__name__)

FFMPEG_BINARY = "ffmpeg"

# How long one transcode may run before it is killed. The figure now lives in `app.limits`
# as `DEFAULT_NORMALIZATION_TIMEOUT_SECONDS`, unchanged and overridable from the environment
# (R1-T3); the reasoning behind it is here, where the transcode is.
#
# This used to be 60 seconds, and the figure was set by a constraint that no longer
# exists: normalization ran on the upload request, so the bound was really "how long may
# a client be made to wait". A 4K HEVC upload blew straight through it and was rejected
# with a 422 before anything had been analysed — the media was fine, the deadline was not.
#
# The work now happens in the worker, where the only thing waiting is the queue, so the
# bound answers a different question: how long may a single job hold the worker before it
# is written off. The file that exposed the old limit — 86 MiB of 3840x2160 HEVC, 13.8
# seconds long — transcodes in 60.2 s on this machine, so the old ceiling was missed by
# fractions of a second. Fifteen minutes is an order of magnitude above that, which leaves
# room for a longer file inside the 100 MiB upload ceiling and for a machine under load,
# without letting one pathological input stall the queue indefinitely.
DERIVATIVE_TEMP_PREFIX = "deepguard-normalized-"
DERIVATIVE_TEMP_SUFFIX = ".mp4"

# The canonical downstream target. NVIDIA SVD takes MP4/H.264 and does not support
# variable frame rate.
CANONICAL_CODEC = "h264"
CANONICAL_PIX_FMT = "yuv420p"

# Major brands that prove the bytes really are an MP4. `isom` and the `isoN` brands are
# the ISO base media file format itself; `mp41`/`mp42` and `avc1` are the MP4 brands
# muxers actually write. QuickTime's `qt  ` is deliberately absent: a MOV is a different
# container that the provider does not take, whatever the upload declared it to be.
MP4_MAJOR_BRANDS = frozenset({"isom", "iso2", "iso4", "iso5", "iso6", "mp41", "mp42", "avc1"})

# Rounds each side up to the nearest even number. Even-dimension video pads by zero
# pixels, so the common case is unaffected.
EVEN_DIMENSION_PAD_FILTER = "pad=ceil(iw/2)*2:ceil(ih/2)*2"

# HDR transfer characteristics as ffprobe names them: HLG and PQ. NVIDIA's hardware
# decoder refuses a stream still tagged with either, even once it is 8-bit H.264 — measured
# 2026-12-02 on an iPhone HLG clip: re-encoded with its HLG tags it was rejected
# (INVALID_ARGUMENT), tonemapped to BT.709 it was accepted, and frame rate and orientation
# made no difference.
HDR_TRANSFERS = frozenset({"arib-std-b67", "smpte2084"})

# Real HDR-to-SDR conversion, not relabelling: linearize, convert BT.2020 primaries to
# BT.709, compress highlights with Hable, re-encode with the BT.709 transfer and matrix in
# limited range. The chain the R16-T6 pilot used (scripts/eval/r16_t6_pilot_dataset.py).
# `format=yuv420p` makes zscale do the RGB->YUV step with the BT.709 matrix instead of
# leaving it to an implicit conversion.
HDR_TO_SDR_TONEMAP_FILTER = (
    "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
    "zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
)
SDR_COLOR_ARGS = (
    "-color_primaries", "bt709",
    "-color_trc", "bt709",
    "-colorspace", "bt709",
    "-color_range", "tv",
)

TONEMAP_AUDIT_COMMENT = f"deepguard-normalization: hdr-to-sdr bt709; {HDR_TO_SDR_TONEMAP_FILTER}"

HASH_CHUNK_SIZE = 1024 * 1024


class NormalizationError(Exception):
    """The media is real video but could not be transcoded into the canonical form."""


class UnsupportedHdrFormat(NormalizationError):
    """HDR media this module cannot convert to SDR faithfully, refused rather than guessed.

    Dolby Vision with no backward-compatible base layer (compatibility id 0, profile 5)
    stores colour in IPTPQc2, which a plain tonemap would render with wrong colours. Being a
    `NormalizationError`, the worker records it as a failed NVIDIA signal named after this
    class, never as a successful transcode.
    """


class NormalizationTimeout(Exception):
    """Transcoding outlived the processing limit and was stopped.

    Deliberately *not* a `NormalizationError`, since R1-T3. The distinction it draws is the
    one the worker acts on: a `NormalizationError` is a fact about the media — ffmpeg looked
    at these bytes and refused them — and the analysis records it as a gap in one evidence
    source and finishes. A timeout is not a fact about the media at all. The same file on an
    idle machine may transcode in a minute and blow through the limit on a loaded one, so
    what a timeout reports is this worker's condition, and recording it against the video
    would attribute the machine's state to the evidence.

    So it sits beside `NormalizationUnavailable` rather than under `NormalizationError`, and
    the class hierarchy is what carries that: the worker's `except NormalizationError` is
    the clause that turns media problems into signals, and a timeout is no longer caught by
    it. It propagates, the job is failed with the class name as its error message, and the
    capacity the analysis was holding is released.
    """


class NormalizationUnavailable(Exception):
    """ffmpeg itself could not be executed — a server problem, not a media problem."""


@dataclass(frozen=True)
class NormalizedMedia:
    """A derivative on local disk, with its own content identity and its own geometry."""

    path: Path
    sha256: str
    # The picture size this derivative was actually written at, measured off it rather than
    # carried over from the source. The transcode is where the two diverge: ffmpeg applies
    # the source's display matrix, so a rotated phone video comes out with its sides
    # swapped, and `EVEN_DIMENSION_PAD_FILTER` can add a row or column on top of that. This
    # is the geometry a detector receives, and it belongs to the artifact, not to the
    # original.
    #
    # Null when the derivative was produced but could not be measured. That is a gap in the
    # record and nothing more — the transcode succeeded, the file is sound, and detection
    # proceeds against it exactly as it would have. See `_probed_dimensions`.
    width: int | None = None
    height: int | None = None


def needs_normalization(metadata: MediaMetadata) -> bool:
    """Decide whether the original can be sent downstream without transcoding.

    Every fact here comes from ffprobe, never from the upload's declared MIME type. A
    client can call a QuickTime file `video/mp4`, so that declaration proves nothing
    about the container; the major brand written inside the file does, and a `qt  ` brand
    is normalized no matter what was declared.

    The bypass is deliberately conservative: it is taken only when every fact the
    provider requires is positively known. An absent, unreadable or unrecognized brand is
    not evidence of an MP4, so it normalizes — as does anything unknown about pixel
    format or frame timing — because guessing wrong means shipping media the detector
    rejects.
    """
    return not (
        metadata.major_brand in MP4_MAJOR_BRANDS
        and metadata.codec_name == CANONICAL_CODEC
        and metadata.pix_fmt == CANONICAL_PIX_FMT
        and metadata.constant_frame_rate
        and not is_hdr(metadata)
    )


def is_hdr(metadata: MediaMetadata) -> bool:
    """True when the stream is HDR-tagged or is Dolby Vision without an SDR-safe base."""
    return (
        metadata.color_transfer in HDR_TRANSFERS
        or metadata.dolby_vision_compatibility == 0
    )


async def _source_requires_tonemap(source: Path) -> bool:
    """Read the source's own colour facts and decide whether it must be tonemapped.

    Probed here rather than carried in, because the worker rebuilds its facts from
    `media_files`, which holds no colour columns.
    """
    try:
        metadata = await probe_media(source)
    except MediaProbeUnavailable as error:
        raise NormalizationUnavailable("ffprobe could not be executed") from error
    except MediaProbeError as error:
        raise NormalizationError("the source could not be probed for colour") from error

    if metadata.dolby_vision_compatibility == 0:
        raise UnsupportedHdrFormat("Dolby Vision without a backward-compatible base layer")

    return metadata.color_transfer in HDR_TRANSFERS


def _format_frame_rate(rate: float) -> str:
    """Render the validated source rate as an explicit constant output rate.

    The source's practical rate is preserved rather than forcing every video to a fixed
    30 fps, which would resample timing for no provider-driven reason.
    """
    return f"{rate:.6f}".rstrip("0").rstrip(".")


async def _run_ffmpeg(source: Path, destination: Path, frame_rate: float) -> None:
    """Transcode the original into the canonical MP4, without a shell.

    Both paths are separate argv entries, so a filename can never be interpreted as
    shell syntax. A transcode that outlives the timeout is killed and reaped rather than
    left running.

    The bound is read per call from `app.limits`, and read once so the figure a timeout
    reports is the one it was judged against.
    """
    timeout_seconds = normalization_timeout_seconds()

    video_filter = EVEN_DIMENSION_PAD_FILTER
    color_args: tuple[str, ...] = ()
    # SDR keeps exactly the argv it always had. HDR is padded first (so zscale's 4:2:0
    # output never meets an odd side), then tonemapped and tagged BT.709. The comment names
    # the operation inside the stored, content-addressed derivative, so the artifact itself
    # records what was done to it.
    if await _source_requires_tonemap(source):
        video_filter = f"{EVEN_DIMENSION_PAD_FILTER},{HDR_TO_SDR_TONEMAP_FILTER}"
        color_args = (*SDR_COLOR_ARGS, "-metadata", f"comment={TONEMAP_AUDIT_COMMENT}")
        logger.info("Tonemapping an HDR source: %s", TONEMAP_AUDIT_COMMENT)

    args = (
        "-nostdin",
        "-y",
        "-i", str(source),
        # P1 analyses the primary video stream; audio is carried when it exists.
        "-map", "0:v:0",
        "-map", "0:a:0?",
        # libx264 with yuv420p cannot encode odd dimensions, which is a property of the
        # encoder rather than a defect in the source. One row/column of padding makes an
        # odd side even and leaves already-even video untouched: nothing is scaled or
        # cropped, so the picture itself survives intact.
        "-vf", video_filter,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", CANONICAL_PIX_FMT,
        *color_args,
        # An explicit rate is what makes the output constant frame rate.
        "-r", _format_frame_rate(frame_rate),
        "-c:a", "aac",
        "-movflags", "+faststart",
        str(destination),
    )

    try:
        process = await asyncio.create_subprocess_exec(
            FFMPEG_BINARY,
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as error:
        raise NormalizationUnavailable("ffmpeg could not be executed") from error

    try:
        _, stderr = await asyncio.wait_for(
            process.communicate(), timeout=timeout_seconds
        )
    except asyncio.TimeoutError:
        _terminate(process)
        await process.wait()
        raise NormalizationTimeout(
            f"ffmpeg timed out after {timeout_seconds}s"
        ) from None

    if process.returncode != 0:
        # stderr is diagnostic only: it can quote container internals and the temp path.
        logger.warning(
            "ffmpeg exited with %s: %s",
            process.returncode,
            stderr.decode("utf-8", "replace").strip(),
        )
        raise NormalizationError(f"ffmpeg exited with {process.returncode}")


def _terminate(process: asyncio.subprocess.Process) -> None:
    try:
        process.kill()
    except ProcessLookupError:
        # The child raced us to exit; the following wait() still reaps it.
        pass


async def _probed_dimensions(derivative: Path) -> tuple[int | None, int | None]:
    """Measure the derivative that was just written, and never fail the transcode over it.

    The measurement is the whole point of doing it here: this is the file a detector will
    be handed, so its geometry is read out of it rather than computed from the source's
    columns and ffmpeg's rotation and padding rules. Those rules are ffmpeg's to change;
    the bytes are not open to interpretation.

    A probe that fails costs the figures and nothing else. The transcode already succeeded —
    ffmpeg wrote a file it was happy with — and the artifact is handed downstream unchanged,
    so turning an unreadable probe into a `NormalizationError` would refuse detectable media
    over a reporting field. The columns stay null, which the report reads as "not recorded".
    """
    try:
        return await probe_dimensions(derivative)
    except (MediaProbeError, MediaProbeUnavailable):
        logger.warning(
            "Measuring the derivative failed; its analysed dimensions go unrecorded.",
            exc_info=True,
        )
        return None, None


def _sha256_of(path: Path) -> str:
    """Hash the derivative bytes; the original's hash identifies a different artifact."""
    hasher = hashlib.sha256()
    with open(path, "rb") as derivative:
        while chunk := derivative.read(HASH_CHUNK_SIZE):
            hasher.update(chunk)

    return hasher.hexdigest()


async def normalize_to_mp4(source: Path, frame_rate: float) -> NormalizedMedia:
    """Produce a canonical MP4/H.264 derivative of the staged original.

    Takes the source's frame rate rather than the whole `MediaMetadata`, because that is
    the only field the transcode uses and the caller is now the worker, which reads its
    facts back out of `media_files` — a table that holds no `major_brand` and so cannot
    reconstruct the probe result. Passing the one figure that matters avoids assembling a
    metadata object out of columns that only half of it came from.

    The original file is only read. On any failure the half-written derivative is
    removed here, so a failed transcode never leaves a temp file behind.
    """
    descriptor, name = tempfile.mkstemp(
        prefix=DERIVATIVE_TEMP_PREFIX, suffix=DERIVATIVE_TEMP_SUFFIX
    )
    os.close(descriptor)
    destination = Path(name)

    try:
        await _run_ffmpeg(source, destination, frame_rate)
        width, height = await _probed_dimensions(destination)
        return NormalizedMedia(
            path=destination,
            sha256=_sha256_of(destination),
            width=width,
            height=height,
        )
    except BaseException:
        try:
            os.unlink(destination)
        except OSError:
            logger.warning("Removing the failed derivative temp file failed.")
        raise
