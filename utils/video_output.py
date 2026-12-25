"""Length conversion and incremental MP4 output for the Wan video VAE."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


FPS = 16
DURATIONS = (5, 60, 240)


def video_lengths(duration=None, num_output_frames=None):
    """Return (latent frames to generate, decoded frames to write)."""
    if duration is None:
        # The original --num_output_frames flag counts latents, with no trim.
        latents = 21 if num_output_frames is None else num_output_frames
        if latents < 1:
            raise ValueError("--num_output_frames must be positive")
        return latents, 1 + 4 * (latents - 1)
    if duration not in DURATIONS or num_output_frames is not None:
        raise ValueError("Specify just one duration preset or a latent frame count")
    # The first latent yields one frame. Each subsequent latent yields four.
    # Round up to three-latent blocks and trim only after decoding.
    target = FPS * duration
    latents = 1 + (target - 1 + 3) // 4
    return 3 * ((latents + 2) // 3), target


@contextmanager
def mp4_writer(path, frame_count):
    """Accept [1,T,3,H,W] float chunks in [0,1]. Publish only a complete MP4."""
    import av

    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, suffix=".mp4", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with av.open(str(temporary), mode="w") as container:
            stream = container.add_stream("libx264", rate=FPS)
            stream.pix_fmt = "yuv420p"
            written = 0

            def write(pixels):
                nonlocal written
                if pixels.ndim != 5 or pixels.shape[0] != 1 or pixels.shape[2] != 3:
                    raise ValueError("Expected a single video with shape [1,T,3,H,W]")
                height, width = pixels.shape[-2:]
                if written == 0:
                    stream.width, stream.height = width, height
                frames = pixels[0, :frame_count - written].permute(0, 2, 3, 1)
                frames = frames.mul(255).round().clamp_(0, 255).to(torch.uint8).contiguous().cpu()
                for rgb in frames.numpy():
                    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                    written += 1

            yield write
            if written != frame_count:
                raise RuntimeError(f"Decoded only {written} of {frame_count} requested frames")
            for packet in stream.encode():
                container.mux(packet)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def cached_decoder(vae, write):
    """Keep temporal VAE state across blocks, never across videos."""
    def decode(latents):
        pixels = vae.decode_to_pixel(latents, use_cache=True)
        write(pixels.mul_(0.5).add_(0.5).clamp_(0, 1))

    vae.model.clear_cache()
    try:
        yield decode
    finally:
        vae.model.clear_cache()
