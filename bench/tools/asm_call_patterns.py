# SPDX-License-Identifier: MIT
"""Single dependency-free authority for dual-ISA machine-code call classification."""

import re

CALL_INSN_BY_ARCH: dict[str, re.Pattern[str]] = {
    "arm64": re.compile(r"^(?:bl|blr|blraa|blraaz|blrab|blrabz)\b"),
    "x86_64": re.compile(
        r"^(?:(?:notrack|bnd|data16|addr32|rex(?:\.[wrxb]+)?|cs|ds|es|fs|gs|ss)\s+)*(?:l?call[qwld]?)\b"
    ),
}
