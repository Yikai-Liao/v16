#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile Google Highway single-step register stencils into cross-OS byte tables.

Uses Clang `--target=aarch64-linux-elf` (NEON 2x2 f64 = 4 lanes in v0..v7) and
`--target=x86_64-linux-elf -mavx2 -mfma` (AVX2 4-lane f64 in ymm0..ymm3) with
`[[clang::musttail]]` so intermediate vector values stay pinned in hardware SIMD
registers across spliced operations without relocations or OS ABI dependencies.
"""

from __future__ import annotations
import os
import struct
import subprocess
import tempfile

STENCIL_CPP = r"""
#define HWY_COMPILE_ONLY_STATIC 1
#include <stdint.h>
#include <hwy/highway.h>

namespace hn = hwy::HWY_NAMESPACE;

#if defined(__aarch64__)
using D2 = hn::FixedTag<double, 2>;
using DI2 = hn::FixedTag<int64_t, 2>;
using VHalf = __Float64x2_t;
#define ST_ARGS \
    intptr_t off, intptr_t end, const uintptr_t* tape, const uintptr_t* tape_base, \
    VHalf v0, VHalf v1, VHalf v2, VHalf v3, VHalf v4, VHalf v5, VHalf v6, VHalf v7
#define ST_PASS off, end, tape, tape_base, v0, v1, v2, v3, v4, v5, v6, v7

extern "C" void v16_stencil_next(ST_ARGS);

#define LOAD_F64(N, VL, VH) \
extern "C" void st_load_f64_##N(ST_ARGS) { \
    const D2 d; \
    const auto* p = reinterpret_cast<const double*>(reinterpret_cast<const char*>(*tape++) + off); \
    VL = hn::LoadU(d, p).raw; VH = hn::LoadU(d, p + 2).raw; \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}
LOAD_F64(0, v0, v1) LOAD_F64(1, v2, v3) LOAD_F64(2, v4, v5) LOAD_F64(3, v6, v7)

#define BCAST_F64(N, VL, VH) \
extern "C" void st_bcast_f64_##N(ST_ARGS) { \
    const D2 d; \
    const double c = *reinterpret_cast<const double*>(tape++); \
    VL = hn::Set(d, c).raw; VH = VL; \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}
BCAST_F64(0, v0, v1) BCAST_F64(1, v2, v3) BCAST_F64(2, v4, v5) BCAST_F64(3, v6, v7)

#define STORE_F64(N, VL, VH) \
extern "C" void st_store_f64_##N(ST_ARGS) { \
    const D2 d; \
    auto* p = reinterpret_cast<double*>(reinterpret_cast<char*>(*tape++) + off); \
    hn::StoreU(hn::Vec<D2>{VL}, d, p); hn::StoreU(hn::Vec<D2>{VH}, d, p + 2); \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}
STORE_F64(0, v0, v1) STORE_F64(1, v2, v3) STORE_F64(2, v4, v5) STORE_F64(3, v6, v7)

#define UN_OP(NM, EXPR_L, EXPR_H) \
extern "C" void st_##NM(ST_ARGS) { \
    const D2 d; (void)d; \
    EXPR_L; EXPR_H; \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}

#define S_L(i) (i==0?v0:(i==1?v2:(i==2?v4:v6)))
#define S_H(i) (i==0?v1:(i==1?v3:(i==2?v5:v7)))

#define GEN_BIN_PAIR(OPNM, FN, D, A, B) \
extern "C" void st_##OPNM##_##D##_##A##_##B(ST_ARGS) { \
    const D2 d; \
    auto rl = hn::FN(hn::Vec<D2>{S_L(A)}, hn::Vec<D2>{S_L(B)}).raw; \
    auto rh = hn::FN(hn::Vec<D2>{S_H(A)}, hn::Vec<D2>{S_H(B)}).raw; \
    S_L(D) = rl; S_H(D) = rh; \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}

#define GEN_FMA_PAIR(OPNM, FN, D, A, B) \
extern "C" void st_##OPNM##_##D##_##A##_##B(ST_ARGS) { \
    const D2 d; \
    auto rl = hn::FN(hn::Vec<D2>{S_L(A)}, hn::Vec<D2>{S_L(B)}, hn::Vec<D2>{S_L(D)}).raw; \
    auto rh = hn::FN(hn::Vec<D2>{S_H(A)}, hn::Vec<D2>{S_H(B)}, hn::Vec<D2>{S_H(D)}).raw; \
    S_L(D) = rl; S_H(D) = rh; \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}

#define GEN_UN_SLOT(OPNM, FN, S) \
extern "C" void st_##OPNM##_##S(ST_ARGS) { \
    const D2 d; \
    S_L(S) = hn::FN(hn::Vec<D2>{S_L(S)}).raw; \
    S_H(S) = hn::FN(hn::Vec<D2>{S_H(S)}).raw; \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}

#elif defined(__x86_64__)
using D4 = hn::FixedTag<double, 4>;
using VFull = __m256d;
#define ST_ARGS \
    intptr_t off, intptr_t end, const uintptr_t* tape, const uintptr_t* tape_base, \
    VFull v0, VFull v1, VFull v2, VFull v3
#define ST_PASS off, end, tape, tape_base, v0, v1, v2, v3

extern "C" void v16_stencil_next(ST_ARGS);

#define S_V(i) (i==0?v0:(i==1?v1:(i==2?v2:v3)))

#define LOAD_F64(N) \
extern "C" void st_load_f64_##N(ST_ARGS) { \
    const D4 d; \
    const auto* p = reinterpret_cast<const double*>(reinterpret_cast<const char*>(*tape++) + off); \
    S_V(N) = hn::LoadU(d, p).raw; \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}
LOAD_F64(0) LOAD_F64(1) LOAD_F64(2) LOAD_F64(3)

#define BCAST_F64(N) \
extern "C" void st_bcast_f64_##N(ST_ARGS) { \
    const D4 d; \
    const double c = *reinterpret_cast<const double*>(tape++); \
    S_V(N) = hn::Set(d, c).raw; \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}
BCAST_F64(0) BCAST_F64(1) BCAST_F64(2) BCAST_F64(3)

#define STORE_F64(N) \
extern "C" void st_store_f64_##N(ST_ARGS) { \
    const D4 d; \
    auto* p = reinterpret_cast<double*>(reinterpret_cast<char*>(*tape++) + off); \
    hn::StoreU(hn::Vec<D4>{S_V(N)}, d, p); \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}
STORE_F64(0) STORE_F64(1) STORE_F64(2) STORE_F64(3)

#define GEN_BIN_PAIR(OPNM, FN, D, A, B) \
extern "C" void st_##OPNM##_##D##_##A##_##B(ST_ARGS) { \
    const D4 d; \
    S_V(D) = hn::FN(hn::Vec<D4>{S_V(A)}, hn::Vec<D4>{S_V(B)}).raw; \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}

#define GEN_FMA_PAIR(OPNM, FN, D, A, B) \
extern "C" void st_##OPNM##_##D##_##A##_##B(ST_ARGS) { \
    const D4 d; \
    S_V(D) = hn::FN(hn::Vec<D4>{S_V(A)}, hn::Vec<D4>{S_V(B)}, hn::Vec<D4>{S_V(D)}).raw; \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}

#define GEN_UN_SQRT(S) \
extern "C" void st_sqrt_##S(ST_ARGS) { \
    const D4 d; \
    S_V(S) = hn::Sqrt(hn::Vec<D4>{S_V(S)}).raw; \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}
#define GEN_UN_NEG(S) \
extern "C" void st_neg_##S(ST_ARGS) { \
    const D4 d; __m256d m; \
    asm("vpcmpeqd %0, %0, %0\n\tvpsllq $63, %0, %0" : "=x"(m)); \
    S_V(S) = hn::Xor(hn::Vec<D4>{S_V(S)}, hn::Vec<D4>{m}).raw; \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}
#define GEN_UN_ABS(S) \
extern "C" void st_abs_##S(ST_ARGS) { \
    const D4 d; __m256d m; \
    asm("vpcmpeqd %0, %0, %0\n\tvpsrlq $1, %0, %0" : "=x"(m)); \
    S_V(S) = hn::And(hn::Vec<D4>{S_V(S)}, hn::Vec<D4>{m}).raw; \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}
GEN_UN_NEG(0) GEN_UN_NEG(1) GEN_UN_NEG(2) GEN_UN_NEG(3)
GEN_UN_ABS(0) GEN_UN_ABS(1) GEN_UN_ABS(2) GEN_UN_ABS(3)
GEN_UN_SQRT(0) GEN_UN_SQRT(1) GEN_UN_SQRT(2) GEN_UN_SQRT(3)
#endif

#if defined(__aarch64__)
#define FOR_SLOTS_1(M, OP, FN) M(OP, FN, 0) M(OP, FN, 1) M(OP, FN, 2) M(OP, FN, 3)
FOR_SLOTS_1(GEN_UN_SLOT, neg, Neg)
FOR_SLOTS_1(GEN_UN_SLOT, abs, Abs)
FOR_SLOTS_1(GEN_UN_SLOT, sqrt, Sqrt)
#endif

#if defined(__aarch64__)
#define GEN_MOV(D, A) \
extern "C" void st_mov_##D##_##A(ST_ARGS) { \
    S_L(D) = S_L(A); S_H(D) = S_H(A); \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}
#else
#define GEN_MOV(D, A) \
extern "C" void st_mov_##D##_##A(ST_ARGS) { \
    S_V(D) = S_V(A); \
    [[clang::musttail]] return v16_stencil_next(ST_PASS); \
}
#endif

GEN_MOV(0, 1) GEN_MOV(0, 2) GEN_MOV(0, 3)
GEN_MOV(1, 0) GEN_MOV(1, 2) GEN_MOV(1, 3)
GEN_MOV(2, 0) GEN_MOV(2, 1) GEN_MOV(2, 3)
GEN_MOV(3, 0) GEN_MOV(3, 1) GEN_MOV(3, 2)

#define FOR_BIN(OP, FN) \
    GEN_BIN_PAIR(OP, FN, 0, 0, 1) GEN_BIN_PAIR(OP, FN, 0, 1, 0) \
    GEN_BIN_PAIR(OP, FN, 0, 0, 2) GEN_BIN_PAIR(OP, FN, 0, 2, 0) \
    GEN_BIN_PAIR(OP, FN, 0, 0, 3) GEN_BIN_PAIR(OP, FN, 0, 3, 0) \
    GEN_BIN_PAIR(OP, FN, 1, 1, 2) GEN_BIN_PAIR(OP, FN, 1, 2, 1) \
    GEN_BIN_PAIR(OP, FN, 1, 1, 3) GEN_BIN_PAIR(OP, FN, 1, 3, 1) \
    GEN_BIN_PAIR(OP, FN, 2, 2, 3) GEN_BIN_PAIR(OP, FN, 2, 3, 2)

FOR_BIN(add, Add)
FOR_BIN(sub, Sub)
FOR_BIN(mul, Mul)
GEN_BIN_PAIR(mul, Mul, 0, 0, 0) GEN_BIN_PAIR(mul, Mul, 1, 1, 1) GEN_BIN_PAIR(mul, Mul, 2, 2, 2) GEN_BIN_PAIR(mul, Mul, 3, 3, 3)
FOR_BIN(div, Div)
FOR_BIN(min, Min)
FOR_BIN(max, Max)

GEN_FMA_PAIR(fma, MulAdd, 0, 1, 2)
GEN_FMA_PAIR(fma, MulAdd, 0, 1, 1)
GEN_FMA_PAIR(fma, MulAdd, 0, 2, 3)
GEN_FMA_PAIR(fma, MulAdd, 1, 2, 3)
GEN_FMA_PAIR(fma, MulAdd, 1, 2, 2)
GEN_FMA_PAIR(fnma, NegMulAdd, 0, 1, 2)
GEN_FMA_PAIR(fnma, NegMulAdd, 0, 1, 1)
GEN_FMA_PAIR(fnma, NegMulAdd, 0, 2, 3)
GEN_FMA_PAIR(fnma, NegMulAdd, 1, 2, 3)
"""

def strip_musttail_jump(fn_name: str, raw: bytes, arch: str) -> bytes:
    if arch == "arm64":
        while len(raw) >= 4 and struct.unpack_from("<I", raw, len(raw) - 4)[0] == 0xD503201F:  # trailing alignment nop
            raw = raw[:-4]
        assert len(raw) >= 8 and len(raw) % 4 == 0, f"bad arm64 len for {fn_name}: {len(raw)}"
        last_u32 = struct.unpack_from("<I", raw, len(raw) - 4)[0]
        assert (last_u32 >> 26) == 0b000101, f"{fn_name}: tail not `b` ({hex(last_u32)})"
        return raw[:-4]
    else:
        # Strip trailing alignment NOPs emitted between Mach-O/ELF symbols (0x90, 0x0f 0x1f ..., 0x66 ...)
        pos = len(raw)
        jmp_pos = -1
        for k in range(max(0, pos - 20), pos - 4):
            if raw[k] == 0xE9 and raw[k + 1 : k + 5] == b"\x00\x00\x00\x00":
                jmp_pos = k
        assert jmp_pos > 0, f"{fn_name}: tail `jmp rel32` not found in {raw[-20:].hex()}"
        return raw[:jmp_pos]


def parse_macho_stencils(buf: bytes, arch: str) -> dict[str, bytes]:
    magic, _, _, _, ncmds, _, _, _ = struct.unpack_from("<IIIIIIII", buf, 0)
    assert magic == 0xFEEDFACF, f"expected 64-bit Mach-O, got {hex(magic)}"
    off = 32
    text_file_off = text_vmaddr = text_size = text_reloff = text_nreloc = 0
    symoff = nsyms = stroff = 0

    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", buf, off)
        if cmd == 0x19:  # LC_SEGMENT_64
            nsects = struct.unpack_from("<I", buf, off + 64)[0]
            soff = off + 72
            for _ in range(nsects):
                sectname = buf[soff : soff + 16].rstrip(b"\x00").decode("ascii")
                segname = buf[soff + 16 : soff + 32].rstrip(b"\x00").decode("ascii")
                addr, size, foff, _, reloff, nreloc = struct.unpack_from("<QQIIII", buf, soff + 32)
                if segname == "__TEXT" and sectname == "__text":
                    text_vmaddr, text_size, text_file_off = addr, size, foff
                    text_reloff, text_nreloc = reloff, nreloc
                soff += 80
        elif cmd == 0x02:  # LC_SYMTAB
            symoff, nsyms, stroff, _ = struct.unpack_from("<IIII", buf, off + 8)
        off += cmdsize

    reloc_addrs = [struct.unpack_from("<iI", buf, text_reloff + i * 8)[0] for i in range(text_nreloc)]

    syms: list[tuple[int, str]] = []
    for i in range(nsyms):
        n_strx, n_type, n_sect, _, n_value = struct.unpack_from("<IBBHQ", buf, symoff + i * 16)
        if (n_type & 0x0E) == 0x0E and n_sect == 1:  # N_SECT in __text
            end = buf.find(b"\x00", stroff + n_strx)
            nm = buf[stroff + n_strx : end].decode("ascii")
            if nm.startswith("_"):
                nm = nm[1:]
            syms.append((n_value, nm))
    syms.sort()

    out: dict[str, bytes] = {}
    for idx, (saddr, nm) in enumerate(syms):
        if not nm.startswith("st_"):
            continue
        eaddr = syms[idx + 1][0] if idx + 1 < len(syms) else (text_vmaddr + text_size)
        rel_start = saddr - text_vmaddr
        rel_end = eaddr - text_vmaddr
        raw = buf[text_file_off + rel_start : text_file_off + rel_end]
        body = strip_musttail_jump(nm, raw, arch)
        for r_off in reloc_addrs:
            if rel_start <= r_off < rel_end:
                assert r_off >= rel_start + len(body), f"{nm} has internal relocation at {r_off - rel_start}!"
        out[nm] = body
    return out


def parse_elf_stencils(buf: bytes, arch: str) -> dict[str, bytes]:
    assert len(buf) >= 64 and buf[:4] == b"\x7fELF", "expected 64-bit ELF object"
    assert buf[4] == 2 and buf[5] == 1, "expected ELF64 little-endian object"
    e_shoff = struct.unpack_from("<Q", buf, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", buf, 58)

    shdrs: list[tuple[int, int, int, int, int, int, int, int]] = []
    for i in range(e_shnum):
        so = e_shoff + i * e_shentsize
        sh_name, sh_type, _, _, sh_offset, sh_size, sh_link, sh_info, _, sh_entsize = struct.unpack_from(
            "<IIQQQQIIQQ", buf, so
        )
        shdrs.append((sh_name, sh_type, sh_offset, sh_size, sh_link, sh_info, sh_entsize, i))

    shstr_off = shdrs[e_shstrndx][2]

    def read_cstr(base: int, off: int) -> str:
        end = buf.find(b"\x00", base + off)
        return buf[base + off : end].decode("ascii")

    text_sects: dict[int, tuple[int, int]] = {}
    reloc_map: dict[int, list[int]] = {}
    symtab_hdr = None

    for sh_name, sh_type, sh_offset, sh_size, sh_link, sh_info, sh_entsize, idx in shdrs:
        sname = read_cstr(shstr_off, sh_name)
        if sh_type == 1 and (sname == ".text" or sname.startswith(".text.")):  # SHT_PROGBITS
            text_sects[idx] = (sh_offset, sh_size)
        elif sh_type == 2:  # SHT_SYMTAB
            symtab_hdr = (sh_offset, sh_size, sh_link, sh_entsize or 24)
        elif sh_type == 4:  # SHT_RELA
            es = sh_entsize or 24
            offs = [struct.unpack_from("<Q", buf, sh_offset + k)[0] for k in range(0, sh_size, es)]
            reloc_map.setdefault(sh_info, []).extend(offs)
        elif sh_type == 9:  # SHT_REL
            es = sh_entsize or 16
            offs = [struct.unpack_from("<Q", buf, sh_offset + k)[0] for k in range(0, sh_size, es)]
            reloc_map.setdefault(sh_info, []).extend(offs)

    assert symtab_hdr is not None and text_sects, "ELF object missing .symtab or .text"
    sym_off, sym_size, str_idx, sym_entsize = symtab_hdr
    str_off = shdrs[str_idx][2]

    syms_by_sect: dict[int, list[tuple[int, int, str]]] = {}
    for k in range(0, sym_size, sym_entsize):
        st_name, st_info, _, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", buf, sym_off + k)
        if st_shndx not in text_sects:
            continue
        sym_type = st_info & 0x0F
        if sym_type not in (0, 2):  # STT_NOTYPE / STT_FUNC
            continue
        nm = read_cstr(str_off, st_name)
        if nm:
            syms_by_sect.setdefault(st_shndx, []).append((st_value, st_size, nm))

    out: dict[str, bytes] = {}
    for sidx, slist in syms_by_sect.items():
        text_off, text_size = text_sects[sidx]
        slist.sort(key=lambda t: t[0])
        relocs = reloc_map.get(sidx, [])
        for i, (saddr, ssize, nm) in enumerate(slist):
            if not nm.startswith("st_"):
                continue
            if ssize > 0:
                eaddr = saddr + ssize
            else:
                eaddr = slist[i + 1][0] if i + 1 < len(slist) else text_size
            raw = buf[text_off + saddr : text_off + eaddr]
            body = strip_musttail_jump(nm, raw, arch)
            for r_off in relocs:
                if saddr <= r_off < eaddr:
                    assert r_off >= saddr + len(body), f"{nm} has internal relocation at {r_off - saddr}!"
            out[nm] = body
    return out


def parse_object_stencils(buf: bytes, arch: str) -> dict[str, bytes]:
    if buf[:4] == b"\x7fELF":
        return parse_elf_stencils(buf, arch)
    return parse_macho_stencils(buf, arch)


def compile_and_extract(hwy_inc: str) -> tuple[dict[str, bytes], dict[str, bytes]]:
    with tempfile.TemporaryDirectory() as td:
        cpp_p = os.path.join(td, "stencils.cpp")
        with open(cpp_p, "w") as f:
            f.write(STENCIL_CPP)
        arm_o = os.path.join(td, "arm64.o")
        x86_o = os.path.join(td, "x86_64.o")

        is_mac = os.uname().sysname == "Darwin"
        t_arm = "arm64-apple-macos14.0" if is_mac else "aarch64-linux-gnu"
        t_x86 = "x86_64-apple-macos14.0" if is_mac else "x86_64-linux-gnu"
        common = ["clang++", "-std=c++20", "-O3", "-fomit-frame-pointer", "-fno-exceptions", "-fno-rtti",
                  "-fno-stack-protector", "-I", hwy_inc]

        r_arm = subprocess.run(common + [f"--target={t_arm}", "-c", cpp_p, "-o", arm_o],
                               capture_output=True, text=True)
        if r_arm.returncode != 0:
            raise RuntimeError("ARM64 compile failed:\n" + r_arm.stderr)
        r_x86 = subprocess.run(common + [f"--target={t_x86}", "-march=x86-64-v3", "-maes", "-mpclmul", "-c", cpp_p, "-o", x86_o],
                               capture_output=True, text=True)
        if r_x86.returncode != 0:
            raise RuntimeError("X86_64 compile failed:\n" + r_x86.stderr)

        return (
            parse_object_stencils(open(arm_o, "rb").read(), "arm64"),
            parse_object_stencils(open(x86_o, "rb").read(), "x86_64"),
        )


def generate_header(arm_map: dict[str, bytes], x86_map: dict[str, bytes], out_path: str) -> None:
    keys = sorted(arm_map.keys())
    assert keys == sorted(x86_map.keys()), "ISA stencil key mismatch!"

    lines = [
        "#pragma once",
        "// Auto-generated by tools/extract_hwy_stencils.py via Clang + Google Highway.",
        "// Cross-OS position-independent SIMD register stencils (ARM64 NEON 4xf64 & x86_64 AVX2 4xf64).",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "namespace v16::substrate::stencils {",
        "",
        "enum class StencilId : uint16_t {",
    ]
    for i, k in enumerate(keys):
        lines.append(f"    {k} = {i},")
    lines.append(f"    Count = {len(keys)}")
    lines.append("};")
    lines.append("")
    lines.append("struct StencilSpan { const uint8_t* ptr; uint16_t len; };")
    lines.append("")

    for isa_name, mp in [("arm64", arm_map), ("x86_64", x86_map)]:
        blob = bytearray()
        offs = []
        for k in keys:
            b = mp[k]
            offs.append((len(blob), len(b), k))
            blob.extend(b)
        lines.append(f"inline constexpr uint8_t kBlob_{isa_name}[{len(blob)}] = {{")
        for i in range(0, len(blob), 16):
            chunk = ", ".join(f"0x{b:02x}" for b in blob[i : i + 16])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append(f"inline constexpr StencilSpan kTable_{isa_name}[{len(keys)}] = {{")
        for off, ln, k in offs:
            lines.append(f"    {{kBlob_{isa_name} + {off}, {ln}}}, // {k}")
        lines.append("};")
        lines.append("")

    lines.append("} // namespace v16::substrate::stencils")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    hwy_inc = os.environ.get("HWY_INCLUDE_DIR", "")
    if not hwy_inc:
        pkg_out = subprocess.run(
            ["pkg-config", "--cflags-only-I", "libhwy"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if pkg_out.startswith("-I"):
            hwy_inc = pkg_out[2:].split()[0]
    if not hwy_inc:
        raise SystemExit("Set HWY_INCLUDE_DIR or install libhwy with pkg-config")
    arm_m, x86_m = compile_and_extract(hwy_inc)
    out_h = os.path.join(os.path.dirname(__file__), "..", "cpp", "include", "substrate", "hwy_stencils_gen.hpp")
    generate_header(arm_m, x86_m, os.path.abspath(out_h))
    arm_sz = sum(len(v) for v in arm_m.values())
    x86_sz = sum(len(v) for v in x86_m.values())
    print(f"Generated {len(arm_m)} Highway stencils: arm64={arm_sz}B, x86_64={x86_sz}B")
