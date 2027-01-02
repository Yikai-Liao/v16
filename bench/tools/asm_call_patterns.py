# SPDX-License-Identifier: MIT
"""Single dependency-free authority for dual-ISA machine-code call classification."""

import re

_X64_PFX = r"(?:(?:notrack|bnd|data16|addr32|rex(?:\.[wrxb]+)?|cs|ds|es|fs|gs|ss)\s+)*"
_X64_JMP_SIZE = r"(?:(?:short|near|far)\s+)?"
_X64_SEG = r"(?:[cdefgs]s:\s*)?"
_X64_REG = r"%?(?:r(?:[abcd]x|[sb]p|[sd]i|(?:[89]|1[0-5])[dwb]?|ip)|e(?:[abcd]x|[sb]p|[sd]i|ip))\b"

CALL_INSN_BY_ARCH: dict[str, re.Pattern[str]] = {
    "arm64": re.compile(
        r"^(?:(?:bl|blr|blraa|blraaz|blrab|blrabz|br|braa|braaz|brab|brabz|svc|hvc|smc)\b"
        r"|ret\s+(?!x30\b|lr\b)\w+)",
        re.IGNORECASE,
    ),
    "x86_64": re.compile(
        rf"^{_X64_PFX}(?:"
        rf"(?:l?call[qwld]?|ljmp[qwld]?|lret[qwld]?|retf[qwld]?|syscall|sysenter|int[13]?)\b"
        rf"|jmp[qwld]?\s+{_X64_JMP_SIZE}(?:"
        rf"{_X64_SEG}(?:(?:qword|dword|fword|far)\s+ptr\b|\[)"
        rf"|\*"
        rf"|{_X64_REG}"
        rf"))",
        re.IGNORECASE,
    ),
}
