
import numpy as np
import pydicom
from io import BytesIO
from PIL import Image, UnidentifiedImageError

from pydicom.pixels import apply_modality_lut, apply_voi_lut
from pydicom.uid import (
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
)

MAX_FILE_SIZE = 10 * 1024 * 1024 
MAX_PIXELS = 20_000_000

class InvalidImageError(ValueError):
        """Raised when uploaded image data is invalid."""


SUPPORTED_SYNTAXES = {
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
}


def decode_png(data: bytes) -> Image.Image:
    """Validate and decode PNG bytes."""

    if not isinstance(data, bytes):
        raise InvalidImageError("Expected image bytes")

    if not data:
        raise InvalidImageError("Empty file")

    if len(data) > MAX_FILE_SIZE:
        raise InvalidImageError("File exceeds 10 MB")

    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise InvalidImageError("Not a PNG file")

    try:
        with Image.open(BytesIO(data)) as image:
            if image.format != "PNG":
                raise InvalidImageError(
                    "File contents must be PNG"
                )

            if image.width * image.height > MAX_PIXELS:
                raise InvalidImageError(
                    "Image dimensions are too large"
                )

            if getattr(image, "n_frames", 1) != 1:
                raise InvalidImageError(
                    "Animated images are not supported"
                )

            image.load()
            return image.convert("RGB")

    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError(
            "Invalid or corrupted PNG image"
        ) from exc



def decode_dicom(data: bytes) -> Image.Image:
    """Decode a supported single-frame DICOM X-ray."""

    if not isinstance(data, bytes):
        raise InvalidImageError("Expected DICOM bytes")

    if not data or len(data) > MAX_FILE_SIZE:
        raise InvalidImageError("Invalid DICOM file size")

    try:
        ds = pydicom.dcmread(
            BytesIO(data),
            force=False,
            stop_before_pixels=False,
        )

        if ds.get("Modality") not in {"CR", "DX"}:
            raise InvalidImageError(
                "Only CR and DX images are supported"
            )

        if ds.file_meta.TransferSyntaxUID not in SUPPORTED_SYNTAXES:
            raise InvalidImageError(
                "Unsupported DICOM transfer syntax"
            )

        if int(ds.get("NumberOfFrames", 1)) != 1:
            raise InvalidImageError(
                "Multi-frame DICOM is not supported"
            )

        if ds.get("PhotometricInterpretation") != "MONOCHROME2":
            raise InvalidImageError(
                "Only MONOCHROME2 is supported"
            )

        if int(ds.get("SamplesPerPixel", 0)) != 1:
            raise InvalidImageError(
                "Only single-channel DICOM is supported"
            )

        if int(ds.get("BitsAllocated", 0)) not in (8, 16):
            raise InvalidImageError(
                "Unsupported pixel storage depth"
            )

        rows = int(ds.Rows)
        columns = int(ds.Columns)

        if rows <= 0 or columns <= 0 or rows * columns > MAX_PIXELS:
            raise InvalidImageError(
                "Invalid DICOM dimensions"
            )

        pixels = ds.pixel_array

        if pixels.shape != (rows, columns):
            raise InvalidImageError(
                "Unexpected DICOM pixel shape"
            )

        # Apply medical display transformations
        pixels = apply_modality_lut(pixels, ds)
        pixels = apply_voi_lut(pixels, ds)
        pixels = np.asarray(pixels, dtype=np.float64)

        if not np.isfinite(pixels).all():
            raise InvalidImageError(
                "Non-finite DICOM pixel values"
            )

        
        min = pixels.min()
        max = pixels.max()

        if max == min:
            normalized = np.zeros_like(pixels,dtype=np.uint8)

        else:
            normalized = (
                (pixels-min)/(max-min) * 255
            ).astype(np.uint8)

        return Image.fromarray(normalized,mode="L")

    except InvalidImageError:
        raise

    except (pydicom.errors.InvalidDicomError,
            AttributeError, KeyError, TypeError,
            ValueError, OSError, RuntimeError) as exc:
        raise InvalidImageError(
            "Invalid or unsupported DICOM image"
        ) from exc




def decode_image(data: bytes) -> Image.Image:
    """Decode a supported PNG or DICOM image."""

    if not isinstance(data, bytes):
        raise InvalidImageError("Expected image bytes")

    if not data or len(data) > MAX_FILE_SIZE:
        raise InvalidImageError("Invalid file size")

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return decode_png(data)

    if len(data) >= 132 and data[128:132] == b"DICM":
        return decode_dicom(data)

    raise InvalidImageError(
        "Unsupported format. Upload PNG or supported DICOM."
    )

