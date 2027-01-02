# SPDX-License-Identifier: MIT
"""Single dependency-free authority for dual-ISA machine-code call classification."""

import re

CALL_INSN_BY_ARCH: dict[str, re.Pattern[str]] = {
    "arm64": re.compile(
        r"^(?:bl|blr|blraa|blraaz|blrab|blrabz|br|braa|braaz|brab|brabz|svc)\b",
        re.IGNORECASE,
    ),
    "x86_64": re.compile(
        r"^(?:(?:notrack|bnd|data16|addr32|rex(?:\.[wrxb]+)?|cs|ds|es|fs|gs|ss)\s+)*"
        r"(?:l?call[qwld]?|ljmp[qwld]?|syscall|sysenter|int[13]?"
        r"|jmp[qwld]?\s+(?:(?:short|near|far)\s+)?"
        r"(?:(?:qword|dword|fword|far)\s+ptr\b|\[|\*|%?(?:r(?:[abcd]x|[sb]p|[sd]i|[89]|1[0-5]|ip)|e(?:[abcd]x|[sb]p|[sd]i|ip))\b)"
        r")\b",
        re.IGNORECASE,
    ),
}
