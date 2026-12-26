#!/usr/bin/env python3
"""Generate a FastDDS 2.14.x UDPv4 interface whitelist profile for legionpc.

Keeps DDS traffic on loopback, active LAN, and Tailscale interfaces while
excluding the isolated E0509 direct ethernet link (110.120.1.0/24) and docker0.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

EXCLUDED_NETS = (
    ipaddress.ip_network("110.120.1.0/24"),  # Direct E0509 controller link
    ipaddress.ip_network("172.17.0.0/16"),   # Docker bridge
)


def _is_excluded_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if not isinstance(addr, ipaddress.IPv4Address):
        return True
    return any(addr in net for net in EXCLUDED_NETS)


def detect_allowed_ipv4s() -> list[str]:
    """Return deduplicated IPv4 addresses suitable for remote ROS 2 DDS."""
    ips: list[str] = ["127.0.0.1"]
    try:
        out = subprocess.check_output(["ip", "-j", "-4", "addr", "show", "up"], text=True, timeout=5)
        ifaces = json.loads(out)
    except Exception:
        return ips

    for info in ifaces:
        ifname = str(info.get("ifname", ""))
        if ifname == "lo" or ifname.startswith(("docker", "br-", "veth", "enp129s0")):
            continue
        for addr_info in info.get("addr_info", []):
            if addr_info.get("family") != "inet":
                continue
            local = str(addr_info.get("local", "")).strip()
            if not local or _is_excluded_ip(local):
                continue
            if local not in ips:
                ips.append(local)
    return ips


def build_fastdds_xml(ips: list[str]) -> str:
    clean_ips: list[str] = []
    for raw in ips:
        ip_str = str(raw).strip()
        if not ip_str:
            continue
        ipaddress.IPv4Address(ip_str)  # Validate IPv4 syntax strictly
        if _is_excluded_ip(ip_str):
            continue
        if ip_str not in clean_ips:
            clean_ips.append(ip_str)
    if "127.0.0.1" not in clean_ips:
        clean_ips.insert(0, "127.0.0.1")

    profiles = ET.Element(
        "profiles",
        {"xmlns": "http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles"},
    )
    tds = ET.SubElement(profiles, "transport_descriptors")
    td = ET.SubElement(tds, "transport_descriptor")
    ET.SubElement(td, "transport_id").text = "legionpc_udpv4"
    ET.SubElement(td, "type").text = "UDPv4"
    wl = ET.SubElement(td, "interfaceWhiteList")
    for ip_str in clean_ips:
        ET.SubElement(wl, "address").text = ip_str

    part = ET.SubElement(
        profiles,
        "participant",
        {"profile_name": "legionpc_remote_ros_profile", "is_default_profile": "true"},
    )
    rtps = ET.SubElement(part, "rtps")
    ut = ET.SubElement(rtps, "userTransports")
    ET.SubElement(ut, "transport_id").text = "legionpc_udpv4"
    ET.SubElement(rtps, "useBuiltinTransports").text = "false"

    ET.indent(profiles, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(profiles, encoding="unicode") + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate FastDDS UDPv4 whitelist XML")
    ap.add_argument("--out", default="/tmp/final-project-dashboard/fastdds_legionpc.xml")
    ap.add_argument("--ips", default="", help="Comma-separated IPv4 override list")
    args = ap.parse_args()

    if args.ips.strip():
        ips = [item.strip() for item in args.ips.split(",") if item.strip()]
    else:
        ips = detect_allowed_ipv4s()

    xml_text = build_fastdds_xml(ips)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(xml_text, encoding="utf-8")
    print(f"WROTE {out_path} ips={','.join(ips)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
