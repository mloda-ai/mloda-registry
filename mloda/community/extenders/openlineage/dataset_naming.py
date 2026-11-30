"""Maps a load's data access identity to an OpenLineage dataset (namespace, name) per the naming spec."""

from __future__ import annotations

import re

from openlineage.client.naming.dataset import ABFSS, GCS, S3, DatasetNaming, LocalFileSystem

_ABFSS_SUFFIX = ".dfs.core.windows.net"


def load_dataset(identity: str, fallback_namespace: str) -> tuple[str, str]:
    """(namespace, name) for s3, gs, abfss, file URIs and absolute local paths (POSIX, or a Windows drive path as `/C:/...`); anything else, or any
    failure, is (fallback_namespace, identity). Never raises."""
    try:
        naming = _naming(identity)
    except Exception:
        naming = None
    if naming is None:
        return fallback_namespace, identity
    try:
        namespace, name = naming.get_namespace(), naming.get_name()
    except Exception:
        return fallback_namespace, identity
    return (namespace, name) if name.strip("/") else (fallback_namespace, identity)


def _naming(identity: str) -> DatasetNaming | None:
    if "?" in identity or "#" in identity:
        return None
    scheme, sep, rest = identity.partition("://")
    if not sep:
        if "@" in identity or "::" in identity:
            return None
        if identity.startswith("/"):
            return LocalFileSystem(path=identity)
        # Windows drive path as the file URI path; a drive root, bare drive and drive-relative path fall back.
        if re.match(r"[A-Za-z]:[\\/]", identity) and identity[2:].strip("/\\"):
            return LocalFileSystem(path="/" + identity.replace("\\", "/"))
        return None
    scheme = scheme.lower()
    authority, slash, path = rest.partition("/")
    path = path if slash else ""
    if scheme == "abfss":
        container, at, host = authority.partition("@")
        if not at or "@" in host or ":" in host or not host.endswith(_ABFSS_SUFFIX):
            return None
        return ABFSS(container=container, service=host[: -len(_ABFSS_SUFFIX)], path=path)
    if "@" in authority or "@" in path:
        return None
    if scheme == "file":
        return LocalFileSystem(path=f"/{path}") if not authority and slash else None
    if ":" in authority:
        return None
    if scheme == "s3":
        return S3(bucket_name=authority, object_key=path)
    if scheme == "gs":
        return GCS(bucket_name=authority, object_key=path)
    return None
