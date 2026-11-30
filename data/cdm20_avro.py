"""Dependency-free streaming reader for gzip-compressed CDM20 Avro OCF files.

The reader consumes one Avro block at a time.  It never materializes the
decompressed multi-gigabyte file and supports the null/deflate codecs used by
the DARPA E5 CADETS release.
"""

from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path
from typing import BinaryIO, Dict, Iterable, Mapping, MutableMapping, Tuple


PRIMITIVES = {
    "null", "boolean", "int", "long", "float", "double", "bytes", "string"
}


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("unexpected end of Avro stream")
    return data


def read_long_stream(stream: BinaryIO) -> int:
    shift = 0
    value = 0
    while True:
        raw = stream.read(1)
        if not raw:
            raise EOFError
        byte = raw[0]
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            break
        shift += 7
        if shift > 70:
            raise ValueError("invalid Avro long")
    return (value >> 1) ^ -(value & 1)


def read_bytes_stream(stream: BinaryIO) -> bytes:
    size = read_long_stream(stream)
    if size < 0:
        raise ValueError("negative Avro bytes length")
    return _read_exact(stream, size)


def read_string_stream(stream: BinaryIO) -> str:
    return read_bytes_stream(stream).decode("utf-8", errors="strict")


def _read_long(buffer: bytes, index: int) -> Tuple[int, int]:
    shift = 0
    value = 0
    while True:
        if index >= len(buffer):
            raise EOFError("truncated Avro block")
        byte = buffer[index]
        index += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            break
        shift += 7
        if shift > 70:
            raise ValueError("invalid Avro long")
    return (value >> 1) ^ -(value & 1), index


def _read_bytes(buffer: bytes, index: int) -> Tuple[bytes, int]:
    size, index = _read_long(buffer, index)
    if size < 0 or index + size > len(buffer):
        raise EOFError("invalid Avro bytes length")
    return buffer[index:index + size], index + size


def _read_string(buffer: bytes, index: int) -> Tuple[str, int]:
    raw, index = _read_bytes(buffer, index)
    return raw.decode("utf-8", errors="strict"), index


def _fullname(schema: Mapping[str, object], namespace: str = "") -> str:
    name = str(schema.get("name", ""))
    selected_namespace = str(schema.get("namespace") or namespace or "")
    return (
        "%s.%s" % (selected_namespace, name)
        if selected_namespace and "." not in name
        else name
    )


def collect_named_schemas(
    schema: object,
    names: MutableMapping[str, object],
    namespace: str = "",
) -> None:
    if isinstance(schema, list):
        for item in schema:
            collect_named_schemas(item, names, namespace)
        return
    if not isinstance(schema, dict):
        return
    schema_type = schema.get("type")
    if isinstance(schema_type, (dict, list)):
        collect_named_schemas(schema_type, names, namespace)
        return
    if schema_type in {"record", "enum", "fixed"} and "name" in schema:
        full = _fullname(schema, namespace)
        names[str(schema["name"])] = schema
        names[full] = schema
        namespace = full.rsplit(".", 1)[0] if "." in full else namespace
    if schema_type == "record":
        for field in schema.get("fields", []):
            collect_named_schemas(field.get("type"), names, namespace)
    elif schema_type == "array":
        collect_named_schemas(schema.get("items"), names, namespace)
    elif schema_type == "map":
        collect_named_schemas(schema.get("values"), names, namespace)


def _resolve(schema: object, names: Mapping[str, object]) -> object:
    if isinstance(schema, str) and schema not in PRIMITIVES:
        return names.get(schema, schema)
    if isinstance(schema, dict):
        schema_type = schema.get("type")
        if isinstance(schema_type, str) and schema_type in names:
            return names[schema_type]
    return schema


def decode_value(
    schema: object,
    buffer: bytes,
    index: int,
    names: Mapping[str, object],
) -> Tuple[object, int]:
    schema = _resolve(schema, names)
    if isinstance(schema, list):
        branch, index = _read_long(buffer, index)
        if branch < 0 or branch >= len(schema):
            raise ValueError("Avro union branch is outside schema")
        return decode_value(schema[branch], buffer, index, names)
    if isinstance(schema, str):
        if schema == "null":
            return None, index
        if schema == "boolean":
            return bool(buffer[index]), index + 1
        if schema in {"int", "long"}:
            return _read_long(buffer, index)
        if schema == "float":
            return struct.unpack("<f", buffer[index:index + 4])[0], index + 4
        if schema == "double":
            return struct.unpack("<d", buffer[index:index + 8])[0], index + 8
        if schema == "bytes":
            return _read_bytes(buffer, index)
        if schema == "string":
            return _read_string(buffer, index)
        raise ValueError("unsupported Avro primitive/reference: %s" % schema)
    if not isinstance(schema, dict):
        raise ValueError("unsupported Avro schema: %r" % (schema,))
    schema_type = _resolve(schema.get("type"), names)
    if isinstance(schema_type, (list, dict)):
        return decode_value(schema_type, buffer, index, names)
    if schema_type == "record":
        output: Dict[str, object] = {"__record_name": str(schema.get("name", ""))}
        for field in schema.get("fields", []):
            output[str(field["name"])], index = decode_value(
                field["type"], buffer, index, names
            )
        return output, index
    if schema_type == "enum":
        symbol_index, index = _read_long(buffer, index)
        symbols = schema.get("symbols", [])
        if not 0 <= symbol_index < len(symbols):
            raise ValueError("Avro enum symbol is outside schema")
        return str(symbols[symbol_index]), index
    if schema_type == "fixed":
        size = int(schema["size"])
        return buffer[index:index + size], index + size
    if schema_type in {"array", "map"}:
        output = [] if schema_type == "array" else {}
        while True:
            count, index = _read_long(buffer, index)
            if count == 0:
                break
            if count < 0:
                count = -count
                _, index = _read_long(buffer, index)
            for _ in range(count):
                if schema_type == "array":
                    value, index = decode_value(schema["items"], buffer, index, names)
                    output.append(value)
                else:
                    key, index = _read_string(buffer, index)
                    output[key], index = decode_value(
                        schema["values"], buffer, index, names
                    )
        return output, index
    return decode_value(str(schema_type), buffer, index, names)


def _read_metadata(stream: BinaryIO) -> Dict[str, bytes]:
    metadata: Dict[str, bytes] = {}
    while True:
        count = read_long_stream(stream)
        if count == 0:
            return metadata
        if count < 0:
            count = -count
            read_long_stream(stream)  # encoded block byte count
        for _ in range(count):
            key = read_string_stream(stream)
            value = read_bytes_stream(stream)
            metadata[key] = value


def iter_ocf_records(path: Path) -> Iterable[Dict[str, object]]:
    """Yield decoded OCF records while holding only one compressed block."""

    with gzip.open(path, "rb") as stream:
        if _read_exact(stream, 4) != b"Obj\x01":
            raise ValueError("not an Avro object container file: %s" % path)
        metadata = _read_metadata(stream)
        if "avro.schema" not in metadata:
            raise ValueError("Avro OCF has no schema metadata")
        schema = json.loads(metadata["avro.schema"].decode("utf-8"))
        names: Dict[str, object] = {}
        collect_named_schemas(schema, names, str(schema.get("namespace", "")))
        sync = _read_exact(stream, 16)
        codec = metadata.get("avro.codec", b"null").decode("ascii")
        if codec not in {"null", "deflate"}:
            raise ValueError("unsupported Avro codec: %s" % codec)
        while True:
            try:
                count = read_long_stream(stream)
            except EOFError:
                break
            block_size = read_long_stream(stream)
            if count < 0 or block_size < 0:
                raise ValueError("negative Avro OCF count/block size")
            block = _read_exact(stream, block_size)
            if codec == "deflate":
                import zlib

                block = zlib.decompress(block, -15)
            index = 0
            for _ in range(count):
                record, index = decode_value(schema, block, index, names)
                if not isinstance(record, dict):
                    raise ValueError("CDM OCF top-level record is not a mapping")
                yield record
            if index != len(block):
                raise ValueError("Avro block has %d undecoded bytes" % (len(block) - index))
            if _read_exact(stream, 16) != sync:
                raise ValueError("Avro OCF sync marker mismatch")
