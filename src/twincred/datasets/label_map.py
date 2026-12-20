"""
Canonical label mappings and class dictionary definitions for CICIoT2023 and Edge-IIoTset.
"""

from typing import Dict

# CICIoT2023 attack classes mapped to 8-class taxonomy (Neto et al., 2023)
CICIOT2023_LABEL_MAP: Dict[str, int] = {
    "BenignTraffic": 0,
    "Benign": 0,
    "DDoS-RSTFINFlood": 1,
    "DDoS-PSHACK_Flood": 1,
    "DDoS-SYN_Flood": 1,
    "DDoS-UDP_Flood": 1,
    "DDoS-TCP_Flood": 1,
    "DDoS-ICMP_Flood": 1,
    "DDoS-ACK_Fragmentation": 1,
    "DDoS-HTTP_Flood": 1,
    "DDoS-ICMP_Fragmentation": 1,
    "DDoS-SlowLoris": 1,
    "DDoS-SynonymousIP_Flood": 1,
    "DDoS-UDP_Fragmentation": 1,
    "DoS-UDP_Flood": 2,
    "DoS-TCP_Flood": 2,
    "DoS-SYN_Flood": 2,
    "DoS-HTTP_Flood": 2,
    "Mirai-greeth_flood": 3,
    "Mirai-udpplain": 3,
    "Mirai-greip_flood": 3,
    "Recon-PingSweep": 4,
    "Recon-OSScan": 4,
    "Recon-PortScan": 4,
    "Recon-HostDiscovery": 4,
    "VulnerabilityScan": 4,
    "DNS_Spoofing": 5,
    "MITM-ArpSpoofing": 5,
    "SqlInjection": 6,
    "CommandInjection": 6,
    "XSS": 6,
    "Backdoor_Malware": 7,
    "Uploading_Attack": 7,
    "BrowserHijacking": 7,
    "DictionaryBruteForce": 7,
}

# Edge-IIoTset 15-class mapping (Ferrag et al., 2022)
EDGE_IIOTSET_LABEL_MAP: Dict[str, int] = {
    "Normal": 0,
    "DDoS_UDP": 1,
    "DDoS_ICMP": 2,
    "SQL_injection": 3,
    "Password": 4,
    "Vulnerability_scanner": 5,
    "DDoS_TCP": 6,
    "DDoS_HTTP": 7,
    "Port_Scanning": 8,
    "Ransomware": 9,
    "Backdoor": 10,
    "Fingerprinting": 11,
    "Uploading": 12,
    "XSS": 13,
    "MITM": 14,
}
