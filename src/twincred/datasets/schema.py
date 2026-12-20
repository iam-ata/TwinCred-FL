"""
Dataset schema definitions and feature exclusion contracts for CICIoT2023 and Edge-IIoTset.
Enforces strict exclusion of leaking keys, metadata, raw timestamps, IP addresses, and flow shortcuts.
"""

from dataclasses import dataclass
from typing import List, Set


@dataclass(frozen=True)
class DatasetSchema:
    name: str
    target_column: str
    excluded_columns: Set[str]
    num_classes: int
    benign_class_name: str
    benign_class_idx: int = 0


# CICIoT2023 Schema contract
CICIOT2023_EXCLUDED: Set[str] = {
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Timestamp",
    "label",
}

CICIOT2023_SCHEMA = DatasetSchema(
    name="CICIoT2023",
    target_column="label",
    excluded_columns=CICIOT2023_EXCLUDED,
    num_classes=8, # 7 attack classes + 1 benign
    benign_class_name="BenignTraffic",
    benign_class_idx=0,
)

# Edge-IIoTset Schema contract
EDGE_IIOTSET_EXCLUDED: Set[str] = {
    "frame.time",
    "ip.src_host",
    "ip.dst_host",
    "arp.src.proto_ipv4",
    "arp.dst.proto_ipv4",
    "tcp.srcport",
    "tcp.dstport",
    "udp.srcport",
    "udp.dstport",
    "udp.port",
    "http.file_data",
    "tcp.payload",
    "tcp.options",
    "mqtt.msg",
    "http.request.full_uri",
    "http.referer",
    "http.request.uri.query",
    "http.request.method",
    "http.request.version",
    "dns.qry.name",
    "mqtt.topic",
    "mqtt.protoname",
    "Attack_type",
    "Attack_label",
}

EDGE_IIOTSET_SCHEMA = DatasetSchema(
    name="Edge-IIoTset",
    target_column="Attack_type",
    excluded_columns=EDGE_IIOTSET_EXCLUDED,
    num_classes=15, # 14 attack types + 1 Normal
    benign_class_name="Normal",
    benign_class_idx=0,
)
