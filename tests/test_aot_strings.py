import json
import struct

import pytest

from cc_prompts.aot_strings import read_aot_strings
from cc_prompts.refresh import refresh
from cc_prompts.strings_extract import extract
from fixture_aot import (
    ALIGNMENT,
    CODE_OFFSET_OFFSET,
    FLAG_HAS_NO_HEADER,
    FLAG_HAS_TEXT,
    FORMAT1_EXPECTED_ROWS,
    FORMAT1_PROSE16,
    FORMAT5_CODED,
    FORMAT5_CODED_MULTI_PAYLOADS,
    FORMAT5_CODED_MULTI_ROWS,
    FORMAT5_EXPECTED_ROWS,
    FORMAT5_HEADER8,
    FORMAT5_LISTED,
    FORMAT5_LISTED_130,
    FORMAT5_LISTED_THREE,
    FORMAT5_REWORDED_REMINDER,
    FORMAT5_SHARED_PREFIX,
    FORMAT5_SHORT,
    FORMAT6_END_UTF8,
    FORMAT6_EXPECTED_ROWS,
    FORMAT6_HIGH_BYTE,
    FORMAT6_HIGH_BYTE_AFTER,
    FORMAT6_HIGH_BYTE_BEFORE,
    FORMAT6_HIGH_F8,
    FORMAT6_INVALID,
    FORMAT6_INVALID_AFTER,
    FORMAT6_INVALID_BEFORE,
    FORMAT6_OUT_OF_RANGE,
    FORMAT6_OVERLONG,
    FORMAT6_UTF8,
    FORMAT_VERSION_OFFSET,
    PAGE,
    SECTION_STRING_HEADERS,
    SECTION_TEXT,
    SECTIONS_OFFSET,
    AotImage,
    build_format1,
    build_format5,
    build_format6,
    encode_coded_texts,
    write_image,
)
from fixture_binary import EXPECTED_ROWS, build_binary
from test_refresh import make_repo, stub_capture
from test_refresh_strings import stub_install

NUMBER_INDEX = {
    "end_of_identifiers": 2,
    "number_of_string_words": 4,
    "number_of_coded_texts": 5,
    "number_of_placed_constants": 6,
}


def _section_entry(image: bytes, section: int) -> tuple[int, int]:
    return struct.unpack_from("<II", image, SECTIONS_OFFSET + 8 * section)


def _patch_section(image: bytes, section: int, offset: int, size: int) -> bytes:
    data = bytearray(image)
    struct.pack_into("<II", data, SECTIONS_OFFSET + 8 * section, offset, size)
    return bytes(data)


def _patch_numbers(image: AotImage, data: bytes, **fields: int) -> bytes:
    patched = bytearray(data)
    numbers_at = image.header_size - 28
    for name, value in fields.items():
        struct.pack_into("<I", patched, numbers_at + 4 * NUMBER_INDEX[name], value)
    return bytes(patched)


def _rows_at(path):
    return [json.loads(line) for line in path.read_text().split("\n")[:-1]]


def _view_blob(total: int, end_of_codes: int) -> bytearray:
    raw = bytearray(total)
    for number in range(41):
        struct.pack_into("<I", raw, number * 4, 63)
    struct.pack_into("<I", raw, 41 * 4, (end_of_codes << 6) | 63)
    return raw


def _set_view(coded: bytearray, number: int, short_words: int, shift: int) -> None:
    struct.pack_into("<I", coded, number * 4, (short_words << 6) | shift)


def _single_group_start(coded: bytes) -> int:
    end_of_codes = struct.unpack_from("<I", coded, 41 * 4)[0] >> 6
    place = struct.unpack_from("<I", coded, end_of_codes)[0]
    return end_of_codes + 4 + place


def _long_code_blob(symbols: list[int], *, length8_count: int = 0, first_byte: int = 0) -> bytes:
    raw = bytearray(455 + len(symbols))
    for number in range(41):
        struct.pack_into("<I", raw, number * 4, 63)
    struct.pack_into("<I", raw, 28 * 4, (180 << 6) | 57)
    struct.pack_into("<I", raw, 29 * 4, (176 << 6) | 63)
    struct.pack_into("<I", raw, 41 * 4, (168 << 6) | 63)
    struct.pack_into("<I", raw, 168, 0)
    struct.pack_into("<H", raw, 176, 0x0100)
    struct.pack_into("<HH", raw, 436, 0, 0)
    raw[440 + 7] = length8_count
    raw[440 + 8] = 1 if symbols else 0
    raw[172] = first_byte
    raw[455 : 455 + len(symbols)] = bytes(symbols)
    return bytes(raw)


def test_format_5_fixture_extracts_the_expected_rows(tmp_path):
    binary = build_format5(tmp_path / "format5.bin")

    rows = extract(binary)

    assert rows == FORMAT5_EXPECTED_ROWS


def test_format_6_fixture_extracts_the_expected_rows(tmp_path):
    binary = build_format6(tmp_path / "format6.bin")

    rows = extract(binary)

    assert rows == FORMAT6_EXPECTED_ROWS


@pytest.mark.parametrize("format_version", [5, 6])
def test_image_form_1_records_resolve_ranges_and_listed_strings(tmp_path, format_version):
    binary = build_format1(tmp_path / f"format{format_version}-form1.bin", format_version)

    assert extract(binary) == FORMAT1_EXPECTED_ROWS


def test_bundle_modules_take_precedence_over_an_aot_image(tmp_path):
    module_bytes = build_binary(tmp_path / "bundle.bin").read_bytes()
    pad = (-len(module_bytes)) % ALIGNMENT
    aot = bytearray(AotImage(format_version=5).to_bytes())
    struct.pack_into("<I", aot, FORMAT_VERSION_OFFSET, 7)
    binary = tmp_path / "bundle-and-aot.bin"
    binary.write_bytes(module_bytes + b"\x00" * pad + bytes(aot))

    assert extract(binary) == EXPECTED_ROWS


def test_modules_that_keep_no_strings_fall_back_to_the_aot_image(tmp_path):
    stray = b"// @bun @bytecode" + b";var z=1;" * 30 + b"\x00"
    pad = (-len(stray)) % ALIGNMENT
    image_bytes = build_format5(tmp_path / "format5.bin").read_bytes()[ALIGNMENT:]
    binary = tmp_path / "stray-and-aot.bin"
    binary.write_bytes(stray + b"\x00" * pad + image_bytes)

    assert extract(binary) == FORMAT5_EXPECTED_ROWS


def test_binary_with_magic_but_no_valid_header_keeps_raising_carved_no_modules(tmp_path):
    binary = tmp_path / "not-an-image.bin"
    binary.write_bytes(b"\x00" * ALIGNMENT + b"BUNAOT01" + b"\x00" * 600)

    with pytest.raises(RuntimeError, match="carved no modules"):
        extract(binary)


def test_magic_with_47_bytes_after_keeps_raising_carved_no_modules(tmp_path):
    binary = tmp_path / "short-magic.bin"
    binary.write_bytes(b"\x00" * ALIGNMENT + b"BUNAOT01" + b"\x00" * 39)

    with pytest.raises(RuntimeError, match="carved no modules"):
        extract(binary)


def test_image_with_code_offset_equal_to_size_keeps_raising_carved_no_modules(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    raw = bytearray(image.to_bytes())
    struct.pack_into("<Q", raw, CODE_OFFSET_OFFSET, image.size)
    binary = write_image(tmp_path / "code-offset-equal-size.bin", bytes(raw))

    with pytest.raises(RuntimeError, match="carved no modules"):
        extract(binary)


def test_unaligned_aot_image_keeps_raising_carved_no_modules(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    binary = tmp_path / "unaligned-image.bin"
    binary.write_bytes(b"\x00" * (1024 + 50) + image.to_bytes())

    with pytest.raises(RuntimeError, match="carved no modules"):
        extract(binary)


def test_aot_image_at_256_byte_aligned_offset_is_ignored(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    binary = tmp_path / "aligned-256-image.bin"
    binary.write_bytes(b"\x00" * 256 + image.to_bytes())

    with pytest.raises(RuntimeError, match="carved no modules"):
        extract(binary)


def test_truncated_image_file_is_not_a_valid_image(tmp_path):
    truncated = AotImage(format_version=5).to_bytes()[:256]
    binary = write_image(tmp_path / "truncated-image.bin", truncated)

    with pytest.raises(RuntimeError, match="carved no modules"):
        extract(binary)


@pytest.mark.parametrize("version", [4, 7])
def test_unsupported_image_format_raises_naming_the_version(tmp_path, version):
    raw = bytearray(AotImage(format_version=6).to_bytes())
    struct.pack_into("<I", raw, FORMAT_VERSION_OFFSET, version)
    binary = write_image(tmp_path / "unsupported-format.bin", bytes(raw))

    with pytest.raises(RuntimeError) as excinfo:
        extract(binary)

    assert f"unsupported Bun AOT image formatVersion {version}" in str(excinfo.value)


def test_aot_image_that_keeps_no_strings_raises_kept_no_strings(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_SHORT)
    binary = write_image(tmp_path / "no-kept-strings.bin", image)

    with pytest.raises(RuntimeError, match="kept no strings"):
        extract(binary)


def test_section_past_the_image_size_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    raw = image.to_bytes()
    offset, _ = _section_entry(raw, 11)

    binary = write_image(
        tmp_path / "section-past-end.bin", _patch_section(raw, 11, offset, image.size)
    )

    with pytest.raises(RuntimeError, match="malformed"):
        extract(binary)


def test_section_ending_at_image_size_is_accepted(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.size = 3 * PAGE
    raw = bytearray(image.to_bytes())
    struct.pack_into("<II", raw, SECTIONS_OFFSET, image.size - 4, 4)
    binary = write_image(tmp_path / "section-at-image-end.bin", bytes(raw))

    assert extract(binary) == [
        {"key": "8fa81872a3ded9c4", "text": FORMAT5_HEADER8, "rules": ["prose"], "occurs": 1}
    ]


def test_string_range_outside_the_text_section_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    raw = image.to_bytes()
    offset, size = _section_entry(raw, SECTION_TEXT)
    assert size > 0

    binary = write_image(
        tmp_path / "range-outside-text.bin", _patch_section(raw, SECTION_TEXT, offset, 0)
    )

    with pytest.raises(RuntimeError, match="malformed"):
        extract(binary)


def test_header_characters_before_text_section_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    raw = bytearray(image.to_bytes())
    header_offset, _ = _section_entry(raw, SECTION_STRING_HEADERS)
    struct.pack_into("<Q", raw, header_offset + 8, image.address)
    binary = write_image(tmp_path / "header-before-text.bin", bytes(raw))

    with pytest.raises(RuntimeError, match="characters lie before the Text section"):
        extract(binary)


def test_missing_listed_string_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.words.append(FLAG_HAS_TEXT | FLAG_HAS_NO_HEADER | 7)
    binary = write_image(tmp_path / "missing-listed.bin", image)

    with pytest.raises(RuntimeError, match="malformed"):
        extract(binary)


def test_listed_string_index_equal_to_long_strings_length_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.add_listed_string(FORMAT5_LISTED)
    image.words.append(FLAG_HAS_TEXT | FLAG_HAS_NO_HEADER | 1)
    binary = write_image(tmp_path / "listed-at-length.bin", image)

    with pytest.raises(RuntimeError, match="listed string 1 lies past"):
        extract(binary)


def test_third_listed_string_resolves(tmp_path):
    image = AotImage(format_version=5)
    image.add_listed_string(FORMAT5_LISTED)
    image.add_listed_string(FORMAT5_LISTED_THREE)
    image.add_listed_string(FORMAT5_SHARED_PREFIX)
    binary = write_image(tmp_path / "three-listed.bin", image)

    assert extract(binary) == [
        {
            "key": "00638c40e0cc1e5c",
            "text": FORMAT5_LISTED_THREE,
            "rules": ["reminder"],
            "occurs": 1,
        },
        {"key": "212baf0ee0d5822a", "text": FORMAT5_LISTED, "rules": ["hook"], "occurs": 1},
        {"key": "e5b5f9823e0ac83e", "text": FORMAT5_SHARED_PREFIX, "rules": ["prose"], "occurs": 1},
    ]


@pytest.mark.parametrize("format_version", [5, 6])
def test_wide_listed_string_decodes_its_full_utf16_text(tmp_path, format_version):
    image = AotImage(format_version=format_version)
    image.add_listed_string(FORMAT1_PROSE16, wide=True)
    binary = write_image(tmp_path / f"wide-listed-{format_version}.bin", image)

    assert extract(binary) == [
        {"key": "dd167f093ef30610", "text": FORMAT1_PROSE16, "rules": ["prose"], "occurs": 1}
    ]


@pytest.mark.parametrize("format_version", [5, 6])
def test_wide_record_listed_string_decodes_its_full_utf16_text(tmp_path, format_version):
    image = AotImage(format_version=format_version, image_form=1)
    image.add_record_listed_string(FORMAT1_PROSE16, wide=True)
    binary = write_image(tmp_path / f"wide-record-listed-{format_version}.bin", image)

    assert extract(binary) == [
        {"key": "dd167f093ef30610", "text": FORMAT1_PROSE16, "rules": ["prose"], "occurs": 1}
    ]


def test_one_word_listed_string_above_127_chars_decodes(tmp_path):
    assert len(FORMAT5_LISTED_130) == 130
    image = AotImage(format_version=5)
    image.add_listed_string(FORMAT5_LISTED_130)
    assert image.listed == [130]
    binary = write_image(tmp_path / "listed-130.bin", image)

    assert extract(binary) == [
        {
            "key": "3c8b294ba9f82f8d",
            "text": FORMAT5_LISTED_130,
            "rules": ["prose"],
            "occurs": 1,
        }
    ]


def test_short_three_word_listed_string_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.listed = [0, 5]
    image.words.append(FLAG_HAS_TEXT | FLAG_HAS_NO_HEADER)
    binary = write_image(tmp_path / "short-listed.bin", image)

    with pytest.raises(RuntimeError, match="malformed"):
        extract(binary)


def test_header_word_past_the_string_headers_section_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.words.append(FLAG_HAS_TEXT | 99)
    binary = write_image(tmp_path / "bad-header-number.bin", image)

    with pytest.raises(RuntimeError, match="malformed"):
        extract(binary)


def test_header_number_equal_to_header_count_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.words.append(FLAG_HAS_TEXT | 1)
    binary = write_image(tmp_path / "header-at-count.bin", image)

    with pytest.raises(RuntimeError, match="header number 1 lies past"):
        extract(binary)


def test_malformed_coded_text_raises_runtime_error(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.coded = bytes(4)
    image.number_of_coded_texts = 1
    binary = write_image(tmp_path / "bad-coded-text.bin", image)

    with pytest.raises(
        RuntimeError, match="malformed Bun AOT image .*: prefix-code place 0 is malformed"
    ):
        extract(binary)


def test_coded_text_blob_shorter_than_prefix_code_place_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.coded = b"\x00\x00"
    image.number_of_coded_texts = 1
    binary = write_image(tmp_path / "short-coded.bin", image)

    with pytest.raises(RuntimeError, match="prefix-code place lies outside"):
        extract(binary)


def test_prefix_code_place_shift_56_is_malformed(tmp_path):
    raw = bytearray(685)
    for number in range(41):
        struct.pack_into("<I", raw, number * 4, (172 << 6) | 56)
    struct.pack_into("<I", raw, 41 * 4, (168 << 6) | 63)
    struct.pack_into("<I", raw, 168, 512)
    struct.pack_into("<H", raw, 172, (8 << 8) | 0)
    raw[684] = 0x00
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.coded = bytes(raw)
    image.number_of_coded_texts = 1
    binary = write_image(tmp_path / "shift-56.bin", image)

    with pytest.raises(RuntimeError, match="prefix-code place 0 is malformed"):
        extract(binary)


def test_coded_text_group_after_group_start_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    raw = _view_blob(300, 168)
    struct.pack_into("<I", raw, 168, 100)
    struct.pack_into("<I", raw, 172, 0)
    image.coded = bytes(raw)
    image.number_of_coded_texts = 9
    binary = write_image(tmp_path / "group-order.bin", image)

    with pytest.raises(RuntimeError, match="coded text group lies outside"):
        extract(binary)


def test_coded_text_index_past_section_end_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    raw = _view_blob(168, 168)
    image.coded = bytes(raw)
    image.number_of_coded_texts = 1
    binary = write_image(tmp_path / "index-past-end.bin", image)

    with pytest.raises(RuntimeError, match="coded text index lies outside"):
        extract(binary)


def test_coded_text_group_start_past_section_end_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.set_coded_texts([FORMAT5_CODED.encode("latin-1")])
    coded = bytearray(image.coded)
    end_of_codes = struct.unpack_from("<I", coded, 41 * 4)[0] >> 6
    struct.pack_into("<I", coded, end_of_codes, 0xFFFFFFFF)
    image.coded = bytes(coded)
    binary = write_image(tmp_path / "group-start-past-end.bin", image)

    with pytest.raises(RuntimeError, match="coded text group starts outside"):
        extract(binary)


@pytest.mark.parametrize("offset_from_end", [0, 1])
def test_coded_text_short_word_past_section_end_is_malformed(tmp_path, offset_from_end):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.set_coded_texts([FORMAT5_CODED.encode("latin-1")])
    coded = bytearray(image.coded)
    _set_view(coded, 28, len(coded) - offset_from_end, 63)
    begin = _single_group_start(coded)
    coded[begin] = 0
    image.coded = bytes(coded)
    binary = write_image(tmp_path / "short-word-past-end.bin", image)

    with pytest.raises(RuntimeError, match="prefix-code short word lies outside"):
        extract(binary)


def test_coded_text_long_word_table_past_section_end_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.set_coded_texts([FORMAT5_CODED.encode("latin-1")])
    coded = bytearray(image.coded)
    short_words = len(coded) - 2
    _set_view(coded, 28, short_words, 57)
    begin = _single_group_start(coded)
    coded[begin] = 0
    coded[short_words + 1] = 0
    image.coded = bytes(coded)
    binary = write_image(tmp_path / "long-table-past-end.bin", image)

    with pytest.raises(RuntimeError, match="prefix-code long-word table lies outside"):
        extract(binary)


def test_coded_text_long_word_bytes_past_section_end_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.set_coded_texts([FORMAT5_CODED.encode("latin-1")])
    coded = bytearray(image.coded)
    coded.extend(b"\x00" * 400)
    short_words = len(coded) - 275
    _set_view(coded, 28, short_words, 57)
    begin = _single_group_start(coded)
    coded[begin] = 0
    coded[short_words + 1] = 0
    coded[short_words + 258] = 1
    coded[short_words + 259] = 0
    image.coded = bytes(coded)
    binary = write_image(tmp_path / "long-bytes-past-end.bin", image)

    with pytest.raises(RuntimeError, match="prefix-code long-word bytes lie outside"):
        extract(binary)


def test_coded_text_long_word_past_section_end_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.set_coded_texts([FORMAT5_CODED.encode("latin-1")])
    coded = bytearray(image.coded)
    coded.extend(b"\x00" * 400)
    short_words = len(coded) - 275
    _set_view(coded, 28, short_words, 57)
    begin = _single_group_start(coded)
    coded[begin] = 0
    coded[short_words + 1] = 0
    for offset in range(256, 268):
        coded[short_words + offset] = 1 if offset == 267 else 0
    image.coded = bytes(coded)
    binary = write_image(tmp_path / "long-word-past-end.bin", image)

    with pytest.raises(RuntimeError, match="prefix-code long word lies outside"):
        extract(binary)


def test_unknown_image_form_is_malformed(tmp_path):
    image = AotImage(format_version=5, image_form=2)
    image.add_header_string(FORMAT5_HEADER8)
    binary = write_image(tmp_path / "bad-image-form.bin", image)

    with pytest.raises(RuntimeError, match="malformed Bun AOT image"):
        extract(binary)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(b"\xc2", id="truncated"),
        pytest.param(b"\xed\xa0\x80", id="low-surrogate"),
        pytest.param(b"\xed\xbf\xbf", id="high-surrogate"),
    ],
)
def test_format_6_coded_text_replaces_invalid_sequence(tmp_path, payload):
    image = AotImage(format_version=6)
    image.set_coded_texts(
        [FORMAT6_INVALID_BEFORE.encode("ascii") + payload + FORMAT6_INVALID_AFTER.encode("ascii")]
    )
    binary = write_image(tmp_path / "invalid-sequence.bin", image)

    rows = extract(binary)

    assert rows == [
        {"key": "6d21d9a91c573356", "text": FORMAT6_INVALID, "rules": ["prose"], "occurs": 1}
    ]


@pytest.mark.parametrize(
    ("raw", "text", "key"),
    [
        pytest.param(b"\xff", FORMAT6_HIGH_BYTE, "de9c6f0c4b0690be", id="ff"),
        pytest.param(b"\xf8", FORMAT6_HIGH_F8, "8819d56338bbfb4f", id="f8"),
    ],
)
def test_format_6_coded_text_maps_raw_high_byte(tmp_path, raw, text, key):
    payload = (
        FORMAT6_HIGH_BYTE_BEFORE.encode("ascii") + raw + FORMAT6_HIGH_BYTE_AFTER.encode("ascii")
    )
    image = AotImage(format_version=6)
    image.set_coded_texts([payload])
    binary = write_image(tmp_path / "high-byte.bin", image)

    rows = extract(binary)

    assert rows == [{"key": key, "text": text, "rules": ["prose"], "occurs": 1}]


@pytest.mark.parametrize(
    ("raw", "text", "key"),
    [
        pytest.param(b"\xe0\x80\x80", FORMAT6_OVERLONG, "d1c70dd260acd645", id="overlong"),
        pytest.param(
            b"\xf4\x90\x80\x80", FORMAT6_OUT_OF_RANGE, "5ad8b9d0cd03404d", id="out-of-range"
        ),
    ],
)
def test_format_6_coded_text_replaces_out_of_range_sequences(tmp_path, raw, text, key):
    payload = FORMAT6_INVALID_BEFORE.encode("ascii") + raw + FORMAT6_INVALID_AFTER.encode("ascii")
    image = AotImage(format_version=6)
    image.set_coded_texts([payload])
    binary = write_image(tmp_path / "out-of-range.bin", image)

    rows = extract(binary)

    assert rows == [{"key": key, "text": text, "rules": ["prose"], "occurs": 1}]


BOUNDARY_UTF8_CASES = [
    (b"\xbf\x80", chr(0xBF) + chr(0x80), "65cd63450eb282b7"),
    (b"\xe0\xa0\x80", chr(0x800), "24bf6fd03655cf2f"),
    (b"\xdf\xbf", chr(0x7FF), "a9799bf2ff539389"),
    (b"\xef\xbf\xbf", chr(0xFFFF), "0bea605fa941fe7b"),
    (b"\xf7\x80\x80\x80", chr(0xFFFD) + chr(0x80) * 3, "d2dca7b70b81f6be"),
    (b"\xc2\x80", chr(0x80), "1d2874e00407c636"),
    (b"\xf0\x90\x80\x80", chr(0x10000), "830ed5931c7f24ad"),
    (b"\xf4\x8f\xbf\xbf", chr(0x10FFFF), "b26f25d326860d5c"),
]


@pytest.mark.parametrize(("raw", "inserted", "key"), BOUNDARY_UTF8_CASES)
def test_format_6_coded_text_decodes_utf8_transitions(tmp_path, raw, inserted, key):
    payload = FORMAT6_INVALID_BEFORE.encode("ascii") + raw + FORMAT6_INVALID_AFTER.encode("ascii")
    image = AotImage(format_version=6)
    image.set_coded_texts([payload])
    binary = write_image(tmp_path / "utf8-transition.bin", image)

    rows = extract(binary)

    expected = FORMAT6_INVALID_BEFORE + inserted + FORMAT6_INVALID_AFTER
    assert rows == [{"key": key, "text": expected, "rules": ["prose"], "occurs": 1}]


def test_format_6_coded_text_decodes_multi_byte_utf8(tmp_path):
    image = AotImage(format_version=6)
    image.set_coded_texts([FORMAT6_UTF8.encode("utf-8")])
    binary = write_image(tmp_path / "utf8-multibyte.bin", image)

    rows = extract(binary)

    assert rows == [
        {"key": "98502acae587ed31", "text": FORMAT6_UTF8, "rules": ["prose"], "occurs": 1}
    ]


@pytest.mark.parametrize("place", ["coded", "inlined"])
def test_format_6_utf8_ending_at_string_end_decodes(tmp_path, place):
    image = AotImage(format_version=6)
    payload = FORMAT6_END_UTF8.encode("utf-8")
    if place == "coded":
        image.set_coded_texts([payload])
    else:
        image.set_inlined_texts([payload])
    binary = write_image(tmp_path / f"utf8-end-{place}.bin", image)

    assert extract(binary) == [
        {"key": "828eb350692c3d45", "text": FORMAT6_END_UTF8, "rules": ["prose"], "occurs": 1}
    ]


@pytest.mark.parametrize("payload", [b"\xc0", b"\xc0x", b"abc\xc0", b"abc\xc0x"])
def test_format_6_coded_text_refuses_malformed_null_escape(tmp_path, payload):
    image = AotImage(format_version=6)
    image.set_coded_texts([payload])
    binary = write_image(tmp_path / "bad-null-escape.bin", image)

    with pytest.raises(RuntimeError, match="malformed null escape"):
        extract(binary)


def test_format_6_four_byte_inlined_strings_count_with_no_texts_is_malformed(tmp_path):
    image = AotImage(format_version=6)
    image.add_header_string(FORMAT5_HEADER8)
    image.inlined = struct.pack("<I", 1)
    binary = write_image(tmp_path / "inlined-count-only.bin", image)

    with pytest.raises(RuntimeError, match="prefix-code place lies outside"):
        extract(binary)


def test_format_6_absent_or_empty_inlined_section_is_skipped(tmp_path):
    image = AotImage(format_version=6)
    image.add_header_string(FORMAT5_HEADER8)
    binary = write_image(tmp_path / "format6-header-only.bin", image)

    assert extract(binary) == [
        {"key": "8fa81872a3ded9c4", "text": FORMAT5_HEADER8, "rules": ["prose"], "occurs": 1}
    ]


@pytest.mark.parametrize("length", [1, 2, 3])
def test_format_6_short_inlined_strings_section_is_skipped(tmp_path, length):
    image = AotImage(format_version=6)
    image.add_header_string(FORMAT5_HEADER8)
    image.inlined = b"\x01" * length
    binary = write_image(tmp_path / f"short-inlined-{length}.bin", image)

    assert extract(binary) == [
        {"key": "8fa81872a3ded9c4", "text": FORMAT5_HEADER8, "rules": ["prose"], "occurs": 1}
    ]


def test_zero_length_header_string_and_zero_word_emit_no_rows(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.add_header_string("")
    image.words.append(0)
    binary = write_image(tmp_path / "empty-string-entries.bin", image)

    assert extract(binary) == [
        {"key": "8fa81872a3ded9c4", "text": FORMAT5_HEADER8, "rules": ["prose"], "occurs": 1}
    ]


def test_occurs_counts_distinct_emitted_entries_and_skips_duplicate_bits(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.words.append(image.words[0])
    image.add_listed_string(FORMAT5_HEADER8)
    binary = write_image(tmp_path / "occurs.bin", image)

    assert extract(binary) == [
        {"key": "8fa81872a3ded9c4", "text": FORMAT5_HEADER8, "rules": ["prose"], "occurs": 2}
    ]


def test_format_5_coded_texts_across_groups_and_long_code_table(tmp_path):
    image = AotImage(format_version=5)
    image.set_coded_texts(FORMAT5_CODED_MULTI_PAYLOADS)
    binary = write_image(tmp_path / "coded-groups.bin", image)

    assert extract(binary) == FORMAT5_CODED_MULTI_ROWS


def test_coded_text_count_multiple_of_eight_decodes_all_entries(tmp_path):
    image = AotImage(format_version=5)
    image.set_coded_texts([FORMAT5_CODED.encode("latin-1")] * 8)
    binary = write_image(tmp_path / "eight-coded-texts.bin", image)

    assert read_aot_strings(binary) == [FORMAT5_CODED] * 8
    assert extract(binary) == [
        {"key": "648a5a4add998b19", "text": FORMAT5_CODED, "rules": ["prose"], "occurs": 8}
    ]


def test_format_5_nine_bit_coded_text_decodes(tmp_path):
    image = AotImage(format_version=5)
    image.set_coded_texts([FORMAT5_CODED.encode("latin-1")], bits_override=9)
    binary = write_image(tmp_path / "nine-bit-coded.bin", image)

    assert extract(binary) == [
        {"key": "648a5a4add998b19", "text": FORMAT5_CODED, "rules": ["prose"], "occurs": 1}
    ]


def test_format_5_fifteen_bit_coded_text_decodes(tmp_path):
    image = AotImage(format_version=5)
    image.set_coded_texts([FORMAT5_CODED.encode("latin-1")], long_bits=15)
    binary = write_image(tmp_path / "fifteen-bit-coded.bin", image)

    assert extract(binary) == [
        {"key": "648a5a4add998b19", "text": FORMAT5_CODED, "rules": ["prose"], "occurs": 1}
    ]


def test_fifteen_bit_long_code_refills_with_fourteen_bits_buffered(tmp_path):
    payload = b"aabaabaabaabaab"
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.set_coded_texts([payload], long_bits=15)
    binary = write_image(tmp_path / "fifteen-bit-refill.bin", image)

    assert read_aot_strings(binary) == [FORMAT5_HEADER8, payload.decode("ascii")]


def test_format_5_long_code_of_length_nine_decodes(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.coded = _long_code_blob([0, 0, ord(".")], length8_count=2, first_byte=2)
    image.number_of_coded_texts = 1
    binary = write_image(tmp_path / "long-code-nine.bin", image)

    assert read_aot_strings(binary) == [FORMAT5_HEADER8, "."]


def test_format_5_exhausted_long_code_table_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.coded = _long_code_blob([])
    image.number_of_coded_texts = 1
    binary = write_image(tmp_path / "exhausted-long-code.bin", image)

    with pytest.raises(RuntimeError, match="prefix code outside its table"):
        extract(binary)


@pytest.mark.parametrize("cut", [3, 4, 8, 16])
def test_truncated_coded_text_blob_is_malformed(tmp_path, cut):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.set_coded_texts([FORMAT5_CODED.encode("latin-1")])
    image.coded = image.coded[:-cut]
    binary = write_image(tmp_path / "truncated-coded.bin", image)

    with pytest.raises(RuntimeError, match="malformed Bun AOT image"):
        extract(binary)


def test_unterminated_coded_text_raises_runtime_error(tmp_path):
    raw = bytearray(180)
    for number in range(41):
        struct.pack_into("<I", raw, number * 4, (176 << 6) | 63)
    struct.pack_into("<I", raw, 41 * 4, (168 << 6) | 63)
    struct.pack_into("<I", raw, 168, 0)
    struct.pack_into("<H", raw, 176, 0x0141)
    struct.pack_into("<H", raw, 178, 0x0141)
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.coded = bytes(raw)
    image.number_of_coded_texts = 1
    binary = write_image(tmp_path / "unterminated-coded.bin", image)

    with pytest.raises(RuntimeError, match="not terminated within its group"):
        extract(binary)


def test_coded_group_consuming_exact_byte_budget_decodes(tmp_path):
    text = FORMAT5_CODED + "a"
    image = AotImage(format_version=5)
    image.coded = encode_coded_texts([text.encode("latin-1")], forced_bits=2, exact=True)
    image.number_of_coded_texts = 1
    binary = write_image(tmp_path / "exact-budget.bin", image)

    assert extract(binary) == [
        {"key": "d6244c8c18302842", "text": text, "rules": ["prose"], "occurs": 1}
    ]


def test_coded_group_terminated_only_by_padding_bits_raises(tmp_path):
    raw = bytearray(181)
    for number in range(41):
        struct.pack_into("<I", raw, number * 4, (176 << 6) | 63)
    struct.pack_into("<I", raw, 41 * 4, (168 << 6) | 63)
    struct.pack_into("<I", raw, 168, 8)
    struct.pack_into("<H", raw, 176, (1 << 8) | ord("a"))
    struct.pack_into("<H", raw, 178, (1 << 8) | 0)
    raw[180] = 0x00
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.coded = bytes(raw)
    image.number_of_coded_texts = 1
    binary = write_image(tmp_path / "padding-terminator.bin", image)

    with pytest.raises(RuntimeError, match="not terminated within its group"):
        extract(binary)


def test_identifier_word_emits_its_header_string(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.words.clear()
    image.end_of_identifiers = 1
    binary = write_image(tmp_path / "identifier-word.bin", image)

    assert extract(binary) == [
        {"key": "8fa81872a3ded9c4", "text": FORMAT5_HEADER8, "rules": ["prose"], "occurs": 1}
    ]


def test_non_placed_constant_word_emits_its_header_string(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    image.words.clear()
    image.constant_words.append(FLAG_HAS_TEXT)
    binary = write_image(tmp_path / "constant-word.bin", image)

    assert extract(binary) == [
        {"key": "8fa81872a3ded9c4", "text": FORMAT5_HEADER8, "rules": ["prose"], "occurs": 1}
    ]


def test_image_form_1_empty_string_record_emits_no_rows(tmp_path):
    image = AotImage(format_version=5, image_form=1)
    image.headers += struct.pack("<II", 0, 0)
    image.words.append(FLAG_HAS_TEXT)
    image.add_header_string(FORMAT5_HEADER8)
    binary = write_image(tmp_path / "empty-record.bin", image)

    assert extract(binary) == [
        {"key": "8fa81872a3ded9c4", "text": FORMAT5_HEADER8, "rules": ["prose"], "occurs": 1}
    ]


def test_number_of_string_words_past_strings_section_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    raw = _patch_numbers(image, image.to_bytes(), number_of_string_words=2)
    binary = write_image(tmp_path / "words-past-section.bin", raw)

    with pytest.raises(RuntimeError, match="numberOfStringWords exceeds"):
        extract(binary)


def test_number_of_placed_constants_past_constants_section_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    raw = _patch_numbers(image, image.to_bytes(), number_of_placed_constants=1)
    binary = write_image(tmp_path / "placed-past-section.bin", raw)

    with pytest.raises(RuntimeError, match="numberOfPlacedConstants exceeds the StringConstants"):
        extract(binary)


def test_end_of_identifiers_past_word_number_range_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    raw = _patch_numbers(image, image.to_bytes(), end_of_identifiers=(1 << 24) + 1)
    binary = write_image(tmp_path / "identifiers-past-range.bin", raw)

    with pytest.raises(RuntimeError, match="endOfIdentifiers exceeds"):
        extract(binary)


def test_number_of_placed_constants_past_word_number_range_is_malformed(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    raw = _patch_numbers(image, image.to_bytes(), number_of_placed_constants=(1 << 24) + 1)
    binary = write_image(tmp_path / "placed-past-range.bin", raw)

    with pytest.raises(
        RuntimeError, match="numberOfPlacedConstants exceeds the 24-bit word number range"
    ):
        extract(binary)


def test_end_of_identifiers_at_word_number_limit_resolves_through_headers(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    raw = _patch_numbers(image, image.to_bytes(), end_of_identifiers=1 << 24)
    binary = write_image(tmp_path / "identifiers-at-limit.bin", raw)

    with pytest.raises(RuntimeError, match="header number 1 lies past"):
        extract(binary)


def test_number_of_placed_constants_at_word_number_limit_checked_against_constants(tmp_path):
    image = AotImage(format_version=5)
    image.add_header_string(FORMAT5_HEADER8)
    raw = _patch_numbers(image, image.to_bytes(), number_of_placed_constants=1 << 24)
    binary = write_image(tmp_path / "placed-at-limit.bin", raw)

    with pytest.raises(RuntimeError, match="numberOfPlacedConstants exceeds the StringConstants"):
        extract(binary)


def test_refresh_writes_and_renders_aot_release_strings(tmp_path, monkeypatch):
    repo = make_repo(tmp_path, "2.1.240")
    monkeypatch.setattr(
        "cc_prompts.refresh.fetch_changelog",
        lambda url: "## 2.1.242\n## 2.1.241\n",
    )
    binaries = {
        "2.1.241": build_format5(tmp_path / "b241.bin"),
        "2.1.242": build_format5(tmp_path / "b242.bin", reword_reminder=True),
    }
    stub_install(monkeypatch, binaries)
    stub_capture(monkeypatch, {})

    body = refresh(repo, tmp_path / "cache")

    v1 = _rows_at(repo / "archive" / "2.1.241" / "strings.jsonl")
    v2 = _rows_at(repo / "archive" / "2.1.242" / "strings.jsonl")
    expected_v1 = [{**row, "rules": ",".join(row["rules"])} for row in FORMAT5_EXPECTED_ROWS]
    expected_v2 = [
        (
            {
                "key": "074677d67f162e67",
                "text": FORMAT5_REWORDED_REMINDER,
                "rules": "reminder",
                "occurs": 1,
            }
            if row["text"] == FORMAT5_LISTED_THREE
            else {**row, "rules": ",".join(row["rules"])}
        )
        for row in FORMAT5_EXPECTED_ROWS
    ]
    assert v1 == expected_v1
    assert v2 == expected_v2
    section = body.split("### 2.1.242", 1)[1]
    assert "#### strings" in section
    assert f"-{FORMAT5_LISTED_THREE}" in section
    assert f"+{FORMAT5_REWORDED_REMINDER}" in section
    assert "full rows: `archive/2.1.242/strings.jsonl`" in section
