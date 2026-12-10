
from io import BytesIO

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    SecondaryCaptureImageStorage,
    generate_uid,
)

from app.image_io import decode_dicom


pixels = np.arange(
    128 * 128, dtype=np.uint16
).reshape(128, 128)

meta = FileMetaDataset()
meta.TransferSyntaxUID = ExplicitVRLittleEndian
meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
meta.MediaStorageSOPInstanceUID = generate_uid()

ds = FileDataset(
    "synthetic.dcm",
    {},
    file_meta=meta,
    preamble=b"\0" * 128,
)

ds.SOPClassUID = meta.MediaStorageSOPClassUID
ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
ds.Modality = "DX"
ds.Rows = 128
ds.Columns = 128
ds.SamplesPerPixel = 1
ds.PhotometricInterpretation = "MONOCHROME2"
ds.BitsAllocated = 16
ds.BitsStored = 16
ds.HighBit = 15
ds.PixelRepresentation = 0
ds.PixelData = pixels.tobytes()

buffer = BytesIO()
pydicom.dcmwrite(
    buffer, ds, enforce_file_format=True
)

image = decode_dicom(buffer.getvalue())

print("Mode:", image.mode)
print("Size:", image.size)

assert image.mode == "L"
assert image.size == (128, 128)

print("DICOM smoke test passed")
