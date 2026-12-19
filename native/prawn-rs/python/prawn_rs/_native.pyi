"""Type stubs for the Rust extension module (src/python.rs)."""

from collections.abc import Buffer

FORMAT_VERSION: int

def render(
    kernel: str,
    width: float,
    height: float,
    background: tuple[int, int, int, int] | None,
    n_ops: int,
    ops: Buffer,
    f32s: Buffer,
    u32s: Buffer,
    u8s: Buffer,
    target: Buffer,
    target_width: int,
    target_height: int,
    antialias: bool = True,
    threads: int = 0,
) -> None: ...
def render_new(
    kernel: str,
    width: float,
    height: float,
    background: tuple[int, int, int, int] | None,
    n_ops: int,
    ops: Buffer,
    f32s: Buffer,
    u32s: Buffer,
    u8s: Buffer,
    image_width: int,
    image_height: int,
    antialias: bool = True,
    threads: int = 0,
) -> bytearray: ...
def render_bytes(
    kernel: str,
    data: Buffer,
    target: Buffer,
    target_width: int,
    target_height: int,
    antialias: bool = True,
    threads: int = 0,
) -> None: ...
def validate(
    width: float,
    height: float,
    background: tuple[int, int, int, int] | None,
    n_ops: int,
    ops: Buffer,
    f32s: Buffer,
    u32s: Buffer,
    u8s: Buffer,
) -> int: ...
def validate_bytes(data: Buffer) -> int: ...
def kernels() -> list[str]: ...
def default_threads() -> int: ...
def mask_cache_info() -> tuple[int, int, int]: ...
def mask_cache_clear() -> None: ...
def set_mask_cache_budget(n: int) -> int: ...
def supported(kernel: str) -> bool: ...
def unavailable_reason(kernel: str) -> str | None: ...
def set_amx_min_cols(n: int) -> int: ...
