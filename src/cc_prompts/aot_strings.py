"""Read the stored strings of a Bun AOT image embedded in a release binary.

Claude Code release binaries up to 2.1.337 embed `// @bun @bytecode` JS source
modules; from 2.1.339 the linux-x64 binary instead embeds a Bun AOT image
(`BUNAOT01`), format 5 through 2.1.346 and format 6 from 2.1.347. The stored
strings live in the Strings, LongStrings, Text, StringConstants, StringHeaders
and (format 6) InlinedStrings sections, laid out per Bun's WebKit AOT reader
(`AOTStoredStrings.cpp`, `AOTPrefixCode.h`, `AOTImageFormat.h`).
"""

import mmap
import struct
from pathlib import Path

MAGIC = b"BUNAOT01"
ALIGNMENT = 512
PAGE_BYTES = 16 * 1024

SIZE_OFFSET = 32
CODE_OFFSET_OFFSET = 40
ADDRESS_OFFSET = 56
FORMAT_VERSION_OFFSET = 72
IMAGE_FORM_BYTE = 80 + 13
SECTIONS_OFFSET = 112
IMAGE_NUMBERS_BYTES = 28

# formatVersion -> (section count, header bytes)
HEADER_LAYOUT = {5: (27, 576), 6: (28, 584)}

SECTION_STRINGS = 11
SECTION_LONG_STRINGS = 12
SECTION_TEXT = 13
SECTION_STRING_CONSTANTS = 15
SECTION_STRING_HEADERS = 17
SECTION_INLINED_STRINGS = 27

WORD_IS_16_BIT = 1 << 24
WORD_IS_ATOM = 1 << 25
WORD_HAS_IDENTIFIER_NUMBER = 1 << 26
WORD_HAS_NO_HEADER = 1 << 27
WORD_HAS_TEXT = 1 << 28
WORD_HAS_LISTED_HASH = 1 << 29
WORD_IS_CODED = 1 << 31
WORD_NUMBER_MASK = (1 << 24) - 1
IDENTIFIER_WORD_FLAGS = WORD_HAS_TEXT | WORD_IS_ATOM | WORD_HAS_IDENTIFIER_NUMBER
PLACED_WORD_FLAGS = WORD_HAS_TEXT | WORD_HAS_NO_HEADER | WORD_IS_CODED | WORD_HAS_LISTED_HASH
HEADER_IS_8_BIT = 1 << 2

TEXTS_IN_GROUP = 8
PREFIX_LENGTH_CODE = 40
NUMBER_OF_TEXT_CODES = 41
END_OF_STREAM = 256
MIN_CODE_POINT_FOR_LENGTH = (0, 0, 0x80, 0x800, 0x10000)


def _codes_by_previous_byte() -> tuple[int, ...]:
    codes = [39] * 256
    for index in range(26):
        codes[ord("a") + index] = index
        codes[ord("A") + index] = 26
    for index in range(10):
        codes[ord("0") + index] = 27
    punctuation = (0, ord("."), ord("("), ord(")"), ord("_"), ord("$"), ord(" "), ord('"'))
    punctuation += (ord("'"), ord("["), ord("]"))
    for offset, byte in enumerate(punctuation):
        codes[byte] = 28 + offset
    return tuple(codes)


CODE_BY_PREVIOUS_BYTE = _codes_by_previous_byte()


class _MalformedImage(Exception):
    """A bounds or structure failure while reading an AOT image."""


def read_aot_strings(binary: Path) -> list[str] | None:
    """Every stored string entry in the binary's Bun AOT image, emission order.

    Returns None when the binary carries no BUNAOT01 image. Raises RuntimeError
    when the image's format is unsupported or its contents are malformed.
    """
    if binary.stat().st_size == 0:
        return None
    try:
        with open(binary, "rb") as handle:
            data = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                return _read_image(data, binary)
            finally:
                data.close()
    except _MalformedImage as exc:
        raise RuntimeError(f"malformed Bun AOT image in {binary}: {exc}") from None


def _read_image(data: mmap.mmap, binary: Path) -> list[str] | None:
    offset = data.find(MAGIC)
    while offset != -1:
        if offset % ALIGNMENT == 0 and _is_image_header(data, offset):
            return _Image(data, offset, binary).stored_strings()
        offset = data.find(MAGIC, offset + 1)
    return None


def _is_image_header(data: mmap.mmap, offset: int) -> bool:
    if len(data) - offset < CODE_OFFSET_OFFSET + 8:
        return False
    size = struct.unpack_from("<Q", data, offset + SIZE_OFFSET)[0]
    code_offset = struct.unpack_from("<Q", data, offset + CODE_OFFSET_OFFSET)[0]
    return (
        size != 0
        and size % PAGE_BYTES == 0
        and code_offset != 0
        and code_offset % PAGE_BYTES == 0
        and code_offset < size
        and size <= len(data) - offset
    )


class _Image:
    """One validated BUNAOT01 image; every out-of-bounds read raises _MalformedImage."""

    def __init__(self, data: mmap.mmap, offset: int, binary: Path) -> None:
        self.data = data
        self.binary = binary
        self.offset = offset
        self.size = struct.unpack_from("<Q", data, offset + SIZE_OFFSET)[0]
        self.format_version = struct.unpack_from("<I", data, offset + FORMAT_VERSION_OFFSET)[0]
        layout = HEADER_LAYOUT.get(self.format_version)
        if layout is None:
            raise RuntimeError(
                f"unsupported Bun AOT image formatVersion {self.format_version} in {binary}"
            )
        self.section_count, self.header_size = layout
        self.address = struct.unpack_from("<Q", data, offset + ADDRESS_OFFSET)[0]
        self.image_form = data[offset + IMAGE_FORM_BYTE]
        if self.image_form not in (0, 1):
            raise _MalformedImage(f"unknown imageForm {self.image_form}")
        self.sections = self._read_sections()
        numbers = struct.unpack_from("<7I", data, offset + self.header_size - IMAGE_NUMBERS_BYTES)
        self.end_of_identifiers = numbers[2]
        self.number_of_string_words = numbers[4]
        self.number_of_coded_texts = numbers[5]
        self.number_of_placed_constants = numbers[6]

    def _read_sections(self) -> list[tuple[int, int]]:
        ranges = []
        for index in range(self.section_count):
            offset, size = struct.unpack_from(
                "<II", self.data, self.offset + SECTIONS_OFFSET + 8 * index
            )
            if offset + size > self.size:
                raise _MalformedImage(
                    f"section {index} range {offset}+{size} lies past image size {self.size}"
                )
            ranges.append((offset, size))
        return ranges

    def _section(self, index: int) -> bytes:
        offset, size = self.sections[index]
        return self.data[self.offset + offset : self.offset + offset + size]

    def _section_words(self, index: int) -> tuple[int, ...]:
        raw = self._section(index)
        count = len(raw) // 4
        return struct.unpack_from(f"<{count}I", raw) if count else ()

    def stored_strings(self) -> list[str]:
        text = self._section(SECTION_TEXT)
        listed = self._section_words(SECTION_LONG_STRINGS)
        headers = self._section(SECTION_STRING_HEADERS)
        constants = self._section_words(SECTION_STRING_CONSTANTS)
        strings = self._section(SECTION_STRINGS)
        word_count = len(strings) // 4
        words = struct.unpack_from(f"<{word_count}I", strings) if word_count else ()

        if self.number_of_string_words > len(words):
            raise _MalformedImage("numberOfStringWords exceeds the Strings section")
        if self.number_of_placed_constants > WORD_NUMBER_MASK + 1:
            raise _MalformedImage("numberOfPlacedConstants exceeds the 24-bit word number range")
        if 2 * self.number_of_placed_constants > len(constants):
            raise _MalformedImage("numberOfPlacedConstants exceeds the StringConstants section")
        if self.end_of_identifiers > WORD_NUMBER_MASK + 1:
            raise _MalformedImage("endOfIdentifiers exceeds the 24-bit word number range")

        coded_bytes = strings[self.number_of_string_words * 4 :]
        number_of_constants = len(constants) - self.number_of_placed_constants
        end_of_words = self.end_of_identifiers + self.number_of_string_words
        has_records = self.image_form == 1
        record_size = 8 if has_records else 24
        header_count = len(headers) // record_size
        address_of_text = self.address + self.sections[SECTION_TEXT][0]

        seen: set[int] = set()
        emitted: list[str] = []
        for index in range(end_of_words + number_of_constants):
            is_placed = end_of_words <= index < end_of_words + self.number_of_placed_constants
            if is_placed:
                word = PLACED_WORD_FLAGS | (index - end_of_words)
            elif index < self.end_of_identifiers:
                word = IDENTIFIER_WORD_FLAGS | index
            elif index < end_of_words:
                word = words[index - self.end_of_identifiers]
            else:
                word = constants[index - end_of_words]
            if not word or word in seen:
                continue
            seen.add(word)
            is_16_bit = bool(word & WORD_IS_16_BIT)
            number = word & WORD_NUMBER_MASK
            if is_placed:
                constant = constants[number]
                text_range = (constant >> 7, constant & 0x7F)
            elif word & WORD_HAS_NO_HEADER:
                text_range = _listed_range(listed, number)
            elif number >= header_count:
                raise _MalformedImage(
                    f"string word {index} header number {number} lies past {header_count} entries"
                )
            elif has_records:
                range_or_index, hash_and_flags = struct.unpack_from("<II", headers, number * 8)
                is_16_bit = bool(hash_and_flags & WORD_IS_16_BIT)
                length = range_or_index & 0xFF
                if length:
                    text_range = (range_or_index >> 8, length)
                elif hash_and_flags:
                    text_range = _listed_range(listed, range_or_index >> 8)
                else:
                    text_range = (0, 0)
            else:
                _, length, characters, hash_and_flags, _ = struct.unpack_from(
                    "<IIQII", headers, number * 24
                )
                if length:
                    is_16_bit = not (hash_and_flags & HEADER_IS_8_BIT)
                    offset = characters - address_of_text
                    if offset < 0:
                        raise _MalformedImage(
                            f"header {number} characters lie before the Text section"
                        )
                    text_range = (offset, length)
                else:
                    text_range = (0, 0)
            offset, length = text_range
            unit = 2 if is_16_bit else 1
            if offset < 0 or length < 0 or offset + length * unit > len(text):
                raise _MalformedImage(f"string {index} range lies outside the Text section")
            if not length:
                continue
            raw = text[offset : offset + length * unit]
            if is_16_bit:
                emitted.append(raw.decode("utf-16-le", "replace"))
            else:
                emitted.append(raw.decode("latin-1"))

        emitted.extend(self._decode_coded(coded_bytes, self.number_of_coded_texts))
        if self.format_version == 6:
            inlined = self._section(SECTION_INLINED_STRINGS)
            if len(inlined) >= 4:
                count = struct.unpack_from("<I", inlined, 0)[0]
                if count:
                    emitted.extend(self._decode_coded(inlined[4:], count))
        return emitted

    def _decode_coded(self, codes: bytes, count: int) -> list[str]:
        if not count:
            return []
        decoded = _decode_coded_texts(codes, count)
        if self.format_version == 6:
            return [_decode_program_string(_replace_null_escape(raw)) for raw in decoded]
        return [raw.decode("latin-1") for raw in decoded]


def _replace_null_escape(raw: bytes) -> bytes:
    escaped = bytearray()
    index = 0
    while index < len(raw):
        byte = raw[index]
        if byte == 0xC0:
            if index + 1 == len(raw) or raw[index + 1] != 0x80:
                raise _MalformedImage("coded text has a malformed null escape")
            escaped.append(0)
            index += 2
            continue
        escaped.append(byte)
        index += 1
    return bytes(escaped)


def _decode_program_string(raw: bytes) -> str:
    out: list[str] = []
    index = 0
    while index < len(raw):
        lead = raw[index]
        if lead < 0x80:
            out.append(chr(lead))
            index += 1
            continue
        if lead < 0xC0 or lead >= 0xF8:
            length = 1
        elif lead < 0xE0:
            length = 2
        elif lead < 0xF0:
            length = 3
        else:
            length = 4
        character = lead if length == 1 else lead & (0x7F >> length)
        whole = index + length <= len(raw)
        for offset in range(1, length if whole else 1):
            if (raw[index + offset] & 0xC0) != 0x80:
                whole = False
                break
            character = (character << 6) | (raw[index + offset] & 0x3F)
        if not whole or character < MIN_CODE_POINT_FOR_LENGTH[length] or character > 0x10FFFF:
            character = 0xFFFD
            length = 1
        elif 0xD800 <= character <= 0xDFFF:
            character = 0xFFFD
        out.append(chr(character))
        index += length
    return "".join(out)


def _listed_range(listed: tuple[int, ...], at: int) -> tuple[int, int]:
    if at >= len(listed):
        raise _MalformedImage(f"listed string {at} lies past the LongStrings section")
    word = listed[at]
    length = word & 0xFF
    if length:
        return word >> 8, length
    if at + 3 > len(listed):
        raise _MalformedImage(f"listed string {at} is shorter than its three-word header")
    return listed[at + 1], listed[at + 2]


def _prefix_view(codes: bytes, number: int) -> tuple[int, int]:
    at = number * 4
    if at + 4 > len(codes):
        raise _MalformedImage("prefix-code place lies outside the coded texts")
    place = int.from_bytes(codes[at : at + 4], "little")
    short_words = place >> 6
    shift = place & 63
    if short_words > len(codes) or shift < 57:
        raise _MalformedImage(f"prefix-code place {number} is malformed")
    return short_words, shift


class _PrefixReader:
    __slots__ = ("bits", "codes", "consumed", "cursor", "end", "number_of_bits", "total_bits")

    def __init__(self, codes: bytes, begin: int, end: int) -> None:
        if not 0 <= begin <= end <= len(codes):
            raise _MalformedImage("coded text group lies outside its section")
        self.codes = codes
        self.cursor = begin
        self.end = end
        self.bits = 0
        self.number_of_bits = 0
        self.consumed = 0
        self.total_bits = (end - begin) * 8

    def _fill(self) -> None:
        codes = self.codes
        cursor = self.cursor
        if self.end - cursor >= 4:
            next_bits = (
                (codes[cursor] << 24)
                | (codes[cursor + 1] << 16)
                | (codes[cursor + 2] << 8)
                | codes[cursor + 3]
            )
            self.cursor = cursor + 4
        else:
            next_bits = 0xFFFFFFFF
            shift = 24
            while cursor < self.end:
                next_bits ^= (0xFF ^ codes[cursor]) << shift
                cursor += 1
                shift -= 8
            self.cursor = cursor
        self.bits |= next_bits << (32 - self.number_of_bits)
        self.number_of_bits += 32

    def read(self, view: tuple[int, int]) -> int:
        short_words, shift = view
        if self.number_of_bits < 15:
            self._fill()
        index = short_words + 2 * (self.bits >> shift)
        codes = self.codes
        if index + 2 > len(codes):
            raise _MalformedImage("prefix-code short word lies outside the coded texts")
        short_word = codes[index] | (codes[index + 1] << 8)
        length = short_word >> 8
        byte = short_word & 0xFF
        if not length:
            length, byte = self._find_long(short_words, shift)
            if not length:
                raise _MalformedImage("coded text uses a prefix code outside its table")
        self.consumed += length
        if self.consumed > self.total_bits:
            raise _MalformedImage("coded text is not terminated within its group")
        self.bits = (self.bits << length) & 0xFFFFFFFFFFFFFFFF
        self.number_of_bits -= length
        return byte

    def _find_long(self, short_words: int, shift: int) -> tuple[int, int]:
        codes = self.codes
        short_code_bits = 64 - shift
        end_of_short = short_words + (2 << short_code_bits)
        if end_of_short + 19 > len(codes):
            raise _MalformedImage("prefix-code long-word table lies outside the coded texts")
        first_word = codes[end_of_short] | (codes[end_of_short + 1] << 8)
        number_of_short = codes[end_of_short + 2] | (codes[end_of_short + 3] << 8)
        numbers_at = end_of_short + 4
        bytes_at = numbers_at + 15 + number_of_short
        if bytes_at > len(codes):
            raise _MalformedImage("prefix-code long-word bytes lie outside the coded texts")
        next_bits = self.bits >> (64 - 15)
        offset = 0
        for length in range(short_code_bits + 1, 16):
            word = next_bits >> (15 - length)
            number = codes[numbers_at + length - 1]
            if ((word - first_word) & 0xFFFFFFFF) < number:
                at = bytes_at + offset + word - first_word
                if at < 0 or at >= len(codes):
                    raise _MalformedImage("prefix-code long word lies outside the coded texts")
                return length, codes[at]
            offset += number
            first_word = (first_word + number) << 1
        return 0, END_OF_STREAM


def _decode_coded_texts(codes: bytes, count: int) -> list[bytes]:
    views = [_prefix_view(codes, number) for number in range(NUMBER_OF_TEXT_CODES)]
    end_of_codes = _prefix_view(codes, NUMBER_OF_TEXT_CODES)[0]
    index_size = ((count + TEXTS_IN_GROUP - 1) // TEXTS_IN_GROUP) * 4
    first_group = end_of_codes + index_size
    if first_group > len(codes):
        raise _MalformedImage("coded text index lies outside its section")

    def group_start(group: int) -> int:
        at = end_of_codes + group * 4
        place = int.from_bytes(codes[at : at + 4], "little")
        start = first_group + place
        if start > len(codes):
            raise _MalformedImage("coded text group starts outside its section")
        return start

    texts: list[bytes] = []
    reader: _PrefixReader
    previous_group = -1
    next_number = 0
    text = bytearray()
    for number in range(count):
        group = number // TEXTS_IN_GROUP
        if group != previous_group:
            begin = group_start(group)
            end = group_start(group + 1) if (group + 1) * TEXTS_IN_GROUP < count else len(codes)
            reader = _PrefixReader(codes, begin, end)
            next_number = group * TEXTS_IN_GROUP
            previous_group = group
        for current in range(next_number, number + 1):
            if current % TEXTS_IN_GROUP:
                prefix_length = reader.read(views[PREFIX_LENGTH_CODE])
                if prefix_length < len(text):
                    del text[prefix_length:]
            else:
                text.clear()
            previous_byte = text[-1] if text else 0
            while True:
                byte = reader.read(views[CODE_BY_PREVIOUS_BYTE[previous_byte]])
                if byte == 0:
                    break
                previous_byte = byte
                text.append(byte)
        next_number = number + 1
        texts.append(bytes(text))
    return texts
