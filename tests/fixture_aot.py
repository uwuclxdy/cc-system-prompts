"""Synthetic Bun AOT (`BUNAOT01`) release binaries for the strings tests.

Every image is hand-built from the measured image-format facts and never from
a real release binary; expected rows are hand-derived from the keep rules and
pin their keys as the first 16 hex chars of the row text's sha256.
"""

import struct
from pathlib import Path

MAGIC = b"BUNAOT01"
ALIGNMENT = 512
PAGE = 16384
HEADER_BYTES = {5: 576, 6: 584}
SECTION_COUNT = {5: 27, 6: 28}
SIZE_OFFSET = 32
CODE_OFFSET_OFFSET = 40
ADDRESS_OFFSET = 56
FORMAT_VERSION_OFFSET = 72
OPTIONS_OFFSET = 80
IMAGE_FORM_OFFSET = OPTIONS_OFFSET + 13
SECTIONS_OFFSET = 112
IMAGE_NUMBERS_OFFSET_FROM_END = 28

SECTION_STRINGS = 11
SECTION_LONG_STRINGS = 12
SECTION_TEXT = 13
SECTION_STRING_CONSTANTS = 15
SECTION_STRING_HEADERS = 17
SECTION_INLINED_STRINGS = 27

FLAG_IS_16_BIT = 1 << 24
FLAG_HAS_NO_HEADER = 1 << 27
FLAG_HAS_TEXT = 1 << 28
FLAG_IS_CODED = 1 << 31
FLAG_HAS_LISTED_HASH = 1 << 29
HEADER_FLAG_IS_8_BIT = 1 << 2

PREFIX_LENGTH_CODE = 40
NUMBER_OF_TEXT_CODES = 41
TEXTS_IN_GROUP = 8

PUNCTUATION = [
    0,
    ord("."),
    ord("("),
    ord(")"),
    ord("_"),
    ord("$"),
    ord(" "),
    ord('"'),
    ord("'"),
    ord("["),
    ord("]"),
]
CODE_BY_PREVIOUS_BYTE = [39] * 256
for _i in range(26):
    CODE_BY_PREVIOUS_BYTE[ord("a") + _i] = _i
for _i in range(26):
    CODE_BY_PREVIOUS_BYTE[ord("A") + _i] = 26
for _i in range(10):
    CODE_BY_PREVIOUS_BYTE[ord("0") + _i] = 27
for _i, _byte in enumerate(PUNCTUATION):
    CODE_BY_PREVIOUS_BYTE[_byte] = 28 + _i


def _encode_table(
    symbols: list[int], forced_bits: int | None = None, long_bits: int | None = None
) -> tuple[bytes, int, dict[int, tuple[int, int]]]:
    """One canonical prefix code table and each symbol's (code width, code value)."""
    count = len(symbols)
    if long_bits is not None:
        short_code_bits = 7
        words_of_length = bytearray(15)
        words_of_length[7] = 1
        words_of_length[long_bits - 1] = count - 1
        table = (
            bytes(2 << short_code_bits)
            + struct.pack("<HH", 0, 0)
            + bytes(words_of_length)
            + bytes(symbols)
        )
        base = 1 << (long_bits - 8)
        mapping = {symbols[0]: (8, 0)}
        mapping.update(
            {symbol: (long_bits, base + index - 1) for index, symbol in enumerate(symbols) if index}
        )
        return table, short_code_bits, mapping
    bits = max(forced_bits or 1, max(1, (count - 1).bit_length()))
    short_code_bits = min(bits, 7)
    short_words = bytearray(2 << short_code_bits)
    if bits <= short_code_bits:
        for value, symbol in enumerate(symbols):
            struct.pack_into("<H", short_words, 2 * value, (bits << 8) | symbol)
    words_of_length = bytearray(15)
    words_of_length[bits - 1] = count
    first_word = 0
    short_word_count = 0
    for length in range(1, short_code_bits + 1):
        first_word = (first_word + words_of_length[length - 1]) << 1
        short_word_count += words_of_length[length - 1]
    table = (
        bytes(short_words)
        + struct.pack("<HH", first_word, short_word_count)
        + bytes(words_of_length)
        + bytes(symbols)
    )
    mapping = {symbol: (bits, value) for value, symbol in enumerate(symbols)}
    return table, short_code_bits, mapping


def encode_coded_texts(
    texts: list[bytes],
    forced_bits: int | None = None,
    long_bits: int | None = None,
    *,
    exact: bool = False,
) -> bytes:
    """The Strings-tail/InlinedStrings blob Bun's CodedTexts reader decodes.

    exact=True requires the final group to end on a byte boundary and drops the
    4-byte tail alignment.
    """
    if not texts:
        return b""
    group_symbols: list[list[tuple[int, int]]] = []
    used: list[set[int]] = [set() for _ in range(NUMBER_OF_TEXT_CODES)]
    for start in range(0, len(texts), TEXTS_IN_GROUP):
        symbols: list[tuple[int, int]] = []
        previous = b""
        for text in texts[start : start + TEXTS_IN_GROUP]:
            front = 0
            if previous:
                limit = min(len(text), len(previous))
                while front < limit and text[front] == previous[front]:
                    front += 1
                symbols.append((PREFIX_LENGTH_CODE, front))
            previous_byte = text[front - 1] if front else 0
            for byte in text[front:]:
                symbols.append((CODE_BY_PREVIOUS_BYTE[previous_byte], byte))
                previous_byte = byte
            symbols.append((CODE_BY_PREVIOUS_BYTE[previous_byte], 0))
            previous = text
        for code, value in symbols:
            used[code].add(value)
        group_symbols.append(symbols)

    codebooks: list[dict[int, tuple[int, int]]] = []
    out = bytearray((NUMBER_OF_TEXT_CODES + 1) * 4)
    for code in range(NUMBER_OF_TEXT_CODES):
        symbols = sorted(used[code] | {0})
        table, short_code_bits, mapping = _encode_table(symbols, forced_bits, long_bits)
        place = (len(out) << 6) | (64 - short_code_bits)
        struct.pack_into("<I", out, code * 4, place)
        out += table
        codebooks.append(mapping)
    struct.pack_into("<I", out, NUMBER_OF_TEXT_CODES * 4, (len(out) << 6) | 63)

    index_at = len(out)
    out += bytes(len(group_symbols) * 4)
    first_group = len(out)
    for group, symbols in enumerate(group_symbols):
        struct.pack_into("<I", out, index_at + group * 4, len(out) - first_group)
        chunk = bytearray()
        buffer = 0
        nbits = 0
        for code, value in symbols:
            width, code_value = codebooks[code][value]
            buffer = (buffer << width) | code_value
            nbits += width
            while nbits >= 8:
                nbits -= 8
                chunk.append((buffer >> nbits) & 0xFF)
                buffer &= (1 << nbits) - 1
        if nbits:
            pad = 8 - nbits
            chunk.append(((buffer << pad) | ((1 << pad) - 1)) & 0xFF)
        out += chunk
    if exact:
        if nbits:
            raise ValueError("coded texts do not end on a byte boundary")
        return bytes(out)
    while len(out) % 4:
        out.append(0)
    return bytes(out)


class AotImage:
    """One synthetic BUNAOT01 image; tests mutate `.sections` or raw bytes."""

    def __init__(self, format_version: int = 5, image_form: int = 0) -> None:
        if format_version not in HEADER_BYTES:
            raise ValueError("fixtures cover image formats 5 and 6 only")
        self.format_version = format_version
        self.image_form = image_form
        self.address = 0x40000000
        self.size = 2 * PAGE
        self.code_offset = PAGE
        self.header_size = HEADER_BYTES[format_version]
        self.sections = [(0, 0)] * SECTION_COUNT[format_version]
        self.text = bytearray()
        self.words: list[int] = []
        self.listed: list[int] = []
        self.headers = bytearray()
        self.placed_constants: list[int] = []
        self.constant_words: list[int] = []
        self.end_of_identifiers = 0
        self.coded = b""
        self.number_of_coded_texts = 0
        self.inlined: bytes | None = None

    def _record_size(self) -> int:
        return 8 if self.image_form == 1 else 24

    def _header_entry_count(self) -> int:
        return len(self.headers) // self._record_size()

    def _store_text(self, raw: bytes) -> int:
        offset = len(self.text)
        self.text += raw
        return offset

    def add_header_string(self, text: str, *, wide: bool = False) -> None:
        if wide:
            raw = text.encode("utf-16-le", "surrogatepass")
            length = len(raw) // 2
        else:
            raw = text.encode("latin-1")
            length = len(raw)
        offset = self._store_text(raw)
        number = self._header_entry_count()
        if self.image_form == 1:
            if length > 255 or offset >= 1 << 24:
                raise ValueError("record range does not fit its word")
            range_or_index = (offset << 8) | length
            hash_and_flags = (FLAG_IS_16_BIT if wide else 0) | 1
            self.headers += struct.pack("<II", range_or_index, hash_and_flags)
        else:
            characters = self.address + self.header_size + offset
            hash_and_flags = 0 if wide else HEADER_FLAG_IS_8_BIT
            self.headers += struct.pack("<IIQII", 0, length, characters, hash_and_flags, 0)
        self.words.append(FLAG_HAS_TEXT | number | (FLAG_IS_16_BIT if wide else 0))

    def _add_listed(self, text: str, *, wide: bool, three_words: bool) -> int:
        if wide:
            raw = text.encode("utf-16-le", "surrogatepass")
            length = len(raw) // 2
        else:
            raw = text.encode("latin-1")
            length = len(raw)
        offset = self._store_text(raw)
        index = len(self.listed)
        if three_words or length > 255 or offset >= 1 << 24:
            self.listed.extend((0, offset, length))
        else:
            self.listed.append((offset << 8) | length)
        return index

    def add_listed_string(self, text: str, *, wide: bool = False, three_words: bool = False) -> int:
        index = self._add_listed(text, wide=wide, three_words=three_words)
        self.words.append(
            FLAG_HAS_TEXT | FLAG_HAS_NO_HEADER | index | (FLAG_IS_16_BIT if wide else 0)
        )
        return index

    def add_record_listed_string(self, text: str, *, wide: bool = False) -> None:
        if self.image_form != 1:
            raise ValueError("record-listed strings need imageForm 1")
        index = self._add_listed(text, wide=wide, three_words=False)
        number = self._header_entry_count()
        range_or_index = index << 8
        hash_and_flags = (FLAG_IS_16_BIT if wide else 0) | 1
        self.headers += struct.pack("<II", range_or_index, hash_and_flags)
        self.words.append(FLAG_HAS_TEXT | number | (FLAG_IS_16_BIT if wide else 0))

    def add_placed_string(self, text: str) -> None:
        raw = text.encode("latin-1")
        offset = self._store_text(raw)
        length = len(raw)
        if length > 127 or offset >= 1 << 25:
            raise ValueError("placed constant range does not fit its word")
        self.placed_constants.append((offset << 7) | length)

    def set_coded_texts(
        self,
        payloads: list[bytes],
        *,
        bits_override: int | None = None,
        long_bits: int | None = None,
    ) -> None:
        self.coded = encode_coded_texts(payloads, bits_override, long_bits)
        self.number_of_coded_texts = len(payloads)

    def set_inlined_texts(self, payloads: list[bytes]) -> None:
        if self.format_version != 6:
            raise ValueError("InlinedStrings exists in format 6 only")
        self.inlined = struct.pack("<I", len(payloads)) + encode_coded_texts(payloads)

    def to_bytes(self) -> bytes:
        blobs: dict[int, bytes] = {}
        text_offset = self.header_size
        blobs[SECTION_TEXT] = bytes(self.text)
        cursor = text_offset + len(self.text)

        def place(section: int, blob: bytes) -> None:
            nonlocal cursor
            cursor = (cursor + 3) // 4 * 4
            self.sections[section] = (cursor, len(blob))
            blobs[section] = blob
            cursor += len(blob)

        place(
            SECTION_STRINGS, b"".join(struct.pack("<I", word) for word in self.words) + self.coded
        )
        place(SECTION_LONG_STRINGS, b"".join(struct.pack("<I", word) for word in self.listed))
        constants = (
            list(self.placed_constants)
            + list(self.constant_words)
            + [0] * len(self.placed_constants)
        )
        place(
            SECTION_STRING_CONSTANTS,
            b"".join(struct.pack("<I", word) for word in constants),
        )
        place(SECTION_STRING_HEADERS, bytes(self.headers))
        if self.format_version == 6:
            place(SECTION_INLINED_STRINGS, self.inlined or b"")
        if cursor > self.size:
            raise ValueError("fixture sections outgrow the image")
        self.sections[SECTION_TEXT] = (text_offset, len(self.text))

        header = bytearray(self.header_size)
        header[0:8] = MAGIC
        struct.pack_into("<Q", header, SIZE_OFFSET, self.size)
        struct.pack_into("<Q", header, CODE_OFFSET_OFFSET, self.code_offset)
        struct.pack_into("<Q", header, ADDRESS_OFFSET, self.address)
        struct.pack_into("<I", header, FORMAT_VERSION_OFFSET, self.format_version)
        header[IMAGE_FORM_OFFSET] = self.image_form
        for index, (offset, size) in enumerate(self.sections):
            struct.pack_into("<II", header, SECTIONS_OFFSET + 8 * index, offset, size)
        struct.pack_into(
            "<7I",
            header,
            self.header_size - IMAGE_NUMBERS_OFFSET_FROM_END,
            0,
            0,
            self.end_of_identifiers,
            self._header_entry_count(),
            len(self.words),
            self.number_of_coded_texts,
            len(self.placed_constants),
        )
        image = bytearray(self.size)
        image[: self.header_size] = header
        for section, blob in blobs.items():
            offset, size = self.sections[section]
            image[offset : offset + size] = blob
        return bytes(image)


def write_image(dest: Path, image: AotImage | bytes) -> Path:
    """Write an image at a 512-byte aligned file offset."""
    data = image.to_bytes() if isinstance(image, AotImage) else image
    prefix = b"JUNK" * 100
    pad = (-len(prefix)) % ALIGNMENT
    dest.write_bytes(prefix + b"\x00" * pad + data)
    return dest


def _row(key: str, text: str, rules: list[str], occurs: int = 1) -> dict:
    return {"key": key, "text": text, "rules": rules, "occurs": occurs}


FORMAT5_HEADER8 = (
    "When you edit a file, always re-run the focused tests and never skip the lint pass."
)
FORMAT5_WIDE_RAW = (
    "When you write “café” ☕ 🎉 to a file, always keep the layout tidy and never drop a character"
    + chr(0xD83D)
)
FORMAT5_WIDE = (
    "When you write “café” ☕ 🎉 to a file, always keep the layout tidy and never drop a character"
    + chr(0xFFFD)
)
FORMAT5_SHARED_PREFIX = (
    "When you edit a file, always re-run the focused tests and never skip the type pass."
)
FORMAT5_LONG_CODE = (
    "IMPORTANT always keep these bytes in order "
    + bytes(range(0x80, 0x100)).decode("latin-1")
    + " and never reorder them across the row"
)
FORMAT5_LISTED = "Register a git hook that formats staged files."
FORMAT5_LISTED_THREE = "Before you reply, read the <system-reminder> block."
FORMAT5_REWORDED_REMINDER = "Before you answer, read the <system-reminder> block."
FORMAT5_PLACED = (
    "Always check the pre-commit hook output before you push the branch, "
    "and never bypass the checks that guard it."
)
FORMAT5_CODED = (
    "When you edit the café notes, always keep one line per entry and never wrap the table."
)
FORMAT5_SHORT = "Run a shell command"

FORMAT6_CODED = (
    "When you build the café"
    + chr(0)
    + "report, always keep one entry per line and never reorder the rows."
)
FORMAT6_INLINED = (
    "When you summarize a café diff, name every file you skipped and do not invent a missing line."
)
FORMAT6_SHORT = "Run a shell command"
FORMAT6_HIGH_BYTE_BEFORE = "When you edit the file, always keep the "
FORMAT6_HIGH_BYTE_AFTER = " byte inline and never reorder the rows below."
FORMAT6_HIGH_BYTE = FORMAT6_HIGH_BYTE_BEFORE + chr(0xFF) + FORMAT6_HIGH_BYTE_AFTER
FORMAT6_HIGH_F8 = FORMAT6_HIGH_BYTE_BEFORE + chr(0xF8) + FORMAT6_HIGH_BYTE_AFTER
FORMAT6_INVALID_BEFORE = "When you edit the file, always keep the "
FORMAT6_INVALID_AFTER = " byte inline and never reorder the rows below."
FORMAT6_INVALID = FORMAT6_INVALID_BEFORE + chr(0xFFFD) + FORMAT6_INVALID_AFTER
FORMAT6_OVERLONG = FORMAT6_INVALID_BEFORE + chr(0xFFFD) + chr(0x80) * 2 + FORMAT6_INVALID_AFTER
FORMAT6_OUT_OF_RANGE = (
    FORMAT6_INVALID_BEFORE + chr(0xFFFD) + chr(0x90) + chr(0x80) * 2 + FORMAT6_INVALID_AFTER
)
FORMAT6_UTF8 = (
    "When you edit the café € 🚀 notes, always keep one line per entry and never wrap the table."
)
FORMAT6_END_UTF8 = (
    "When you edit the café notes, always keep one line per entry "
    "and never reorder the rows in the café"
)
FORMAT5_LISTED_130 = (
    "When you edit a file, always keep one line per entry and never reorder the rows "
    "in the table you are reviewing before you save it."
)

FORMAT5_EXPECTED_ROWS = [
    _row(
        "a654b78f6cee5d45",
        FORMAT5_PLACED,
        ["hook", "prose"],
    ),
    _row("00638c40e0cc1e5c", FORMAT5_LISTED_THREE, ["reminder"]),
    _row("212baf0ee0d5822a", FORMAT5_LISTED, ["hook"]),
    _row("8fa81872a3ded9c4", FORMAT5_HEADER8, ["prose"]),
    _row("648a5a4add998b19", FORMAT5_CODED, ["prose"]),
    _row("8bb72b270cb7e2cc", FORMAT5_WIDE, ["prose"]),
]

FORMAT5_CODED_MULTI_ROWS = [
    _row("a654b78f6cee5d45", FORMAT5_PLACED, ["hook", "prose"]),
    _row("00638c40e0cc1e5c", FORMAT5_LISTED_THREE, ["reminder"]),
    _row("a4cf286fcb62eb66", FORMAT5_LONG_CODE, ["prose"]),
    _row("212baf0ee0d5822a", FORMAT5_LISTED, ["hook"]),
    _row("8fa81872a3ded9c4", FORMAT5_HEADER8, ["prose"]),
    _row("e5b5f9823e0ac83e", FORMAT5_SHARED_PREFIX, ["prose"]),
    _row("648a5a4add998b19", FORMAT5_CODED, ["prose"]),
    _row("dde946a897408f6c", FORMAT6_INLINED, ["prose"]),
]

FORMAT5_CODED_MULTI_PAYLOADS = [
    FORMAT5_HEADER8.encode("latin-1"),
    FORMAT5_SHARED_PREFIX.encode("latin-1"),
    FORMAT5_SHORT.encode("latin-1"),
    FORMAT5_CODED.encode("latin-1"),
    FORMAT5_PLACED.encode("latin-1"),
    FORMAT5_LISTED.encode("latin-1"),
    FORMAT5_LISTED_THREE.encode("latin-1"),
    FORMAT6_INLINED.encode("latin-1"),
    FORMAT5_LONG_CODE.encode("latin-1"),
]

FORMAT6_EXPECTED_ROWS = [
    _row("39622f370d85cba6", FORMAT6_CODED, ["prose"]),
    _row("dde946a897408f6c", FORMAT6_INLINED, ["prose"]),
]

FORMAT1_PROSE16 = (
    "When you write café ☕ notes to a file, always keep the layout tidy "
    "and never drop a character."
)
FORMAT1_EXPECTED_ROWS = [
    _row("212baf0ee0d5822a", FORMAT5_LISTED, ["hook"]),
    _row("8fa81872a3ded9c4", FORMAT5_HEADER8, ["prose"]),
    _row("dd167f093ef30610", FORMAT1_PROSE16, ["prose"]),
]


def _format5_payloads(reword_reminder: bool) -> tuple[AotImage, str]:
    image = AotImage(format_version=5, image_form=0)
    image.add_header_string(FORMAT5_HEADER8)
    image.add_header_string(FORMAT5_WIDE_RAW, wide=True)
    image.add_header_string(FORMAT5_SHORT)
    image.add_listed_string(FORMAT5_LISTED)
    reminder = FORMAT5_REWORDED_REMINDER if reword_reminder else FORMAT5_LISTED_THREE
    image.add_listed_string(reminder, three_words=True)
    image.add_placed_string(FORMAT5_PLACED)
    image.set_coded_texts([FORMAT5_CODED.encode("latin-1")])
    return image, reminder


def build_format5(dest: Path, *, reword_reminder: bool = False) -> Path:
    image, _ = _format5_payloads(reword_reminder)
    return write_image(dest, image)


def build_format6(dest: Path) -> Path:
    image = AotImage(format_version=6, image_form=0)
    image.add_header_string(FORMAT6_SHORT)
    image.set_coded_texts([FORMAT6_CODED.encode("utf-8").replace(b"\x00", b"\xc0\x80")])
    image.set_inlined_texts([FORMAT6_INLINED.encode("utf-8")])
    return write_image(dest, image)


def build_format1(dest: Path, format_version: int = 5) -> Path:
    image = AotImage(format_version=format_version, image_form=1)
    image.add_header_string(FORMAT5_HEADER8)
    image.add_header_string(FORMAT1_PROSE16, wide=True)
    image.add_header_string(FORMAT5_SHORT)
    image.add_record_listed_string(FORMAT5_LISTED)
    return write_image(dest, image)
