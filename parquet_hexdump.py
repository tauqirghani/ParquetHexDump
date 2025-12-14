#!/usr/bin/env python3
"""
Parquet Hexdump Utility
Displays hexadecimal dump of a parquet file with structure-aware coloring.
"""

import sys
import argparse
import struct
from dataclasses import dataclass
from typing import List, Tuple, Optional
from enum import Enum

try:
    import pyarrow.parquet as pq
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False


class Color:
    """ANSI color codes for terminal output."""
    RESET = '\033[0m'
    BOLD = '\033[1m'

    # Section colors
    MAGIC = '\033[95m'      # Bright Magenta
    HEADER = '\033[94m'     # Bright Blue
    METADATA = '\033[92m'   # Bright Green
    DATA = '\033[93m'       # Bright Yellow
    FOOTER = '\033[96m'     # Bright Cyan
    OFFSET = '\033[90m'     # Gray

    # Column colors (rotating palette)
    COLUMNS = [
        '\033[91m',   # Bright Red
        '\033[92m',   # Bright Green
        '\033[93m',   # Bright Yellow
        '\033[94m',   # Bright Blue
        '\033[95m',   # Bright Magenta
        '\033[96m',   # Bright Cyan
        '\033[31m',   # Red
        '\033[32m',   # Green
        '\033[33m',   # Yellow
        '\033[34m',   # Blue
        '\033[35m',   # Magenta
        '\033[36m',   # Cyan
    ]

    @staticmethod
    def disable():
        """Disable all colors."""
        Color.RESET = ''
        Color.BOLD = ''
        Color.MAGIC = ''
        Color.HEADER = ''
        Color.METADATA = ''
        Color.DATA = ''
        Color.FOOTER = ''
        Color.OFFSET = ''
        Color.COLUMNS = [''] * len(Color.COLUMNS)


class SectionType(Enum):
    """Types of sections in a Parquet file."""
    MAGIC_HEADER = "Magic Header"
    FILE_METADATA = "File Metadata"
    ROW_GROUP = "Row Group"
    COLUMN_CHUNK = "Column Chunk"
    DATA_PAGE = "Data Page"
    FOOTER_METADATA = "Footer Metadata"
    FOOTER_LENGTH = "Footer Length"
    MAGIC_FOOTER = "Magic Footer"
    UNKNOWN = "Unknown"


@dataclass
class Section:
    """Represents a section in the Parquet file."""
    start: int
    end: int
    section_type: SectionType
    name: str
    color: str
    column_index: Optional[int] = None


class ThriftParser:
    """Simple Thrift Compact Protocol parser for Parquet metadata."""

    # Thrift types
    T_STOP = 0
    T_TRUE = 1
    T_FALSE = 2
    T_BYTE = 3
    T_I16 = 4
    T_I32 = 5
    T_I64 = 6
    T_DOUBLE = 7
    T_BINARY = 8
    T_LIST = 9
    T_SET = 10
    T_MAP = 11
    T_STRUCT = 12

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def read_varint(self) -> int:
        """Read a variable-length integer."""
        result = 0
        shift = 0
        while self.pos < len(self.data):
            byte = self.data[self.pos]
            self.pos += 1
            result |= (byte & 0x7f) << shift
            if not (byte & 0x80):
                break
            shift += 7
        return result

    def read_zigzag(self) -> int:
        """Read a zigzag-encoded integer."""
        n = self.read_varint()
        return (n >> 1) ^ -(n & 1)

    def skip_field(self, field_type: int):
        """Skip a field based on its type."""
        if field_type == self.T_TRUE or field_type == self.T_FALSE:
            pass
        elif field_type == self.T_BYTE:
            self.pos += 1
        elif field_type == self.T_I16 or field_type == self.T_I32 or field_type == self.T_I64:
            self.read_zigzag()
        elif field_type == self.T_DOUBLE:
            self.pos += 8
        elif field_type == self.T_BINARY:
            length = self.read_varint()
            self.pos += length
        elif field_type == self.T_STRUCT:
            self.skip_struct()
        elif field_type == self.T_LIST or field_type == self.T_SET:
            self.skip_list()
        elif field_type == self.T_MAP:
            self.skip_map()

    def skip_struct(self):
        """Skip an entire struct."""
        while self.pos < len(self.data):
            field_header = self.data[self.pos]
            self.pos += 1

            field_type = field_header & 0x0f
            if field_type == self.T_STOP:
                break

            field_delta = (field_header & 0xf0) >> 4
            if field_delta == 0:
                self.read_zigzag()

            self.skip_field(field_type)

    def skip_list(self):
        """Skip a list."""
        size_and_type = self.data[self.pos]
        self.pos += 1

        size = (size_and_type & 0xf0) >> 4
        element_type = size_and_type & 0x0f

        if size == 15:
            size = self.read_varint()

        for _ in range(size):
            self.skip_field(element_type)

    def skip_map(self):
        """Skip a map."""
        size = self.read_varint()
        if size > 0:
            key_value_type = self.data[self.pos]
            self.pos += 1
            key_type = (key_value_type & 0xf0) >> 4
            value_type = key_value_type & 0x0f

            for _ in range(size):
                self.skip_field(key_type)
                self.skip_field(value_type)


@dataclass
class ColumnChunkMetadata:
    """Metadata for a column chunk."""
    file_offset: int
    total_compressed_size: int
    column_index: int
    column_name: str


class ParquetAnalyzer:
    """Analyzes Parquet file structure."""

    MAGIC = b'PAR1'

    def __init__(self, file_path: str):
        self.file_path = file_path
        self.sections: List[Section] = []
        self.column_chunks: List[ColumnChunkMetadata] = []

    def parse_column_metadata(self, metadata_bytes: bytes) -> List[ColumnChunkMetadata]:
        """Parse column chunk metadata from Thrift-encoded footer."""
        chunks = []
        try:
            parser = ThriftParser(metadata_bytes)

            # Parse FileMetaData struct
            # We're looking for field 4 (row_groups) which is a list of RowGroup structs
            column_index = 0

            while parser.pos < len(metadata_bytes):
                if parser.pos >= len(metadata_bytes) - 1:
                    break

                field_header = metadata_bytes[parser.pos]
                parser.pos += 1

                field_type = field_header & 0x0f
                if field_type == ThriftParser.T_STOP:
                    break

                field_delta = (field_header & 0xf0) >> 4
                if field_delta == 0:
                    field_id = parser.read_zigzag()
                else:
                    field_id = field_delta

                # Field 4 is row_groups (LIST of RowGroup)
                if field_id == 4 and field_type == ThriftParser.T_LIST:
                    chunks = self.parse_row_groups(parser, metadata_bytes)
                    break
                else:
                    parser.skip_field(field_type)

        except Exception as e:
            print(f"Warning: Could not parse column metadata: {e}", file=sys.stderr)

        return chunks

    def parse_row_groups(self, parser: ThriftParser, data: bytes) -> List[ColumnChunkMetadata]:
        """Parse row groups to extract column chunk information."""
        chunks = []
        try:
            # Read list header
            size_and_type = data[parser.pos]
            parser.pos += 1

            size = (size_and_type & 0xf0) >> 4
            if size == 15:
                size = parser.read_varint()

            # Parse each RowGroup
            for rg_idx in range(size):
                col_idx = self.parse_row_group_columns(parser, data, len(chunks))

        except Exception as e:
            print(f"Warning: Error parsing row groups: {e}", file=sys.stderr)

        return chunks

    def parse_row_group_columns(self, parser: ThriftParser, data: bytes, start_col_idx: int) -> int:
        """Parse a single row group to extract column chunks."""
        column_index = start_col_idx

        try:
            # Parse RowGroup struct
            while parser.pos < len(data):
                if parser.pos >= len(data) - 1:
                    break

                field_header = data[parser.pos]
                parser.pos += 1

                field_type = field_header & 0x0f
                if field_type == ThriftParser.T_STOP:
                    break

                field_delta = (field_header & 0xf0) >> 4
                if field_delta == 0:
                    field_id = parser.read_zigzag()
                else:
                    field_id = field_delta

                # Field 1 is columns (LIST of ColumnChunk)
                if field_id == 1 and field_type == ThriftParser.T_LIST:
                    column_index = self.parse_column_chunks(parser, data, column_index)
                else:
                    parser.skip_field(field_type)

        except Exception as e:
            print(f"Warning: Error parsing row group: {e}", file=sys.stderr)

        return column_index

    def parse_column_chunks(self, parser: ThriftParser, data: bytes, start_col_idx: int) -> int:
        """Parse column chunks from a row group."""
        column_index = start_col_idx

        try:
            # Read list header
            size_and_type = data[parser.pos]
            parser.pos += 1

            size = (size_and_type & 0xf0) >> 4
            if size == 15:
                size = parser.read_varint()

            # Parse each ColumnChunk
            for _ in range(size):
                offset, compressed_size = self.parse_column_chunk(parser, data)
                if offset is not None and compressed_size is not None:
                    self.column_chunks.append(ColumnChunkMetadata(
                        file_offset=offset,
                        total_compressed_size=compressed_size,
                        column_index=column_index,
                        column_name=f"Column {column_index}"
                    ))
                    column_index += 1

        except Exception as e:
            print(f"Warning: Error parsing column chunks: {e}", file=sys.stderr)

        return column_index

    def parse_column_chunk(self, parser: ThriftParser, data: bytes) -> Tuple[Optional[int], Optional[int]]:
        """Parse a single ColumnChunk to extract file_offset and compressed size."""
        file_offset = None
        compressed_size = None

        try:
            # Parse ColumnChunk struct
            while parser.pos < len(data):
                if parser.pos >= len(data) - 1:
                    break

                field_header = data[parser.pos]
                parser.pos += 1

                field_type = field_header & 0x0f
                if field_type == ThriftParser.T_STOP:
                    break

                field_delta = (field_header & 0xf0) >> 4
                if field_delta == 0:
                    field_id = parser.read_zigzag()
                else:
                    field_id = field_delta

                # Field 2 is file_offset (I64)
                if field_id == 2 and field_type == ThriftParser.T_I64:
                    file_offset = parser.read_zigzag()
                # Field 1 is meta_data (ColumnMetaData struct)
                elif field_id == 1 and field_type == ThriftParser.T_STRUCT:
                    compressed_size = self.parse_column_metadata_struct(parser, data)
                else:
                    parser.skip_field(field_type)

        except Exception as e:
            print(f"Warning: Error parsing column chunk: {e}", file=sys.stderr)

        return file_offset, compressed_size

    def parse_column_metadata_struct(self, parser: ThriftParser, data: bytes) -> Optional[int]:
        """Parse ColumnMetaData struct to get total_compressed_size."""
        compressed_size = None

        try:
            while parser.pos < len(data):
                if parser.pos >= len(data) - 1:
                    break

                field_header = data[parser.pos]
                parser.pos += 1

                field_type = field_header & 0x0f
                if field_type == ThriftParser.T_STOP:
                    break

                field_delta = (field_header & 0xf0) >> 4
                if field_delta == 0:
                    field_id = parser.read_zigzag()
                else:
                    field_id = field_delta

                # Field 5 is total_compressed_size (I64)
                if field_id == 5 and field_type == ThriftParser.T_I64:
                    compressed_size = parser.read_zigzag()
                else:
                    parser.skip_field(field_type)

        except Exception as e:
            print(f"Warning: Error parsing column metadata: {e}", file=sys.stderr)

        return compressed_size

    def parse_with_pyarrow(self, file_size: int) -> List[Section]:
        """Parse Parquet file using pyarrow library."""
        try:
            meta = pq.read_metadata(self.file_path)

            # Calculate sequential column offsets
            offset = 4  # Start after magic header

            for rg_idx in range(meta.num_row_groups):
                rg = meta.row_group(rg_idx)

                for col_idx in range(rg.num_columns):
                    col = rg.column(col_idx)
                    size = col.total_compressed_size

                    # Get column name and type
                    col_name = meta.schema.column(col_idx).name
                    col_type = col.physical_type

                    color = Color.COLUMNS[col_idx % len(Color.COLUMNS)]
                    self.sections.append(Section(
                        offset,
                        offset + size,
                        SectionType.COLUMN_CHUNK,
                        f"Column '{col_name}' ({col_type})",
                        color,
                        col_idx
                    ))

                    offset += size

            return True

        except Exception as e:
            print(f"Warning: Could not parse with pyarrow: {e}", file=sys.stderr)
            return False

    def analyze(self) -> List[Section]:
        """Analyze the Parquet file and identify sections."""
        try:
            with open(self.file_path, 'rb') as f:
                # Read entire file
                data = f.read()
                file_size = len(data)

                if file_size < 12:
                    print("Error: File too small to be a valid Parquet file", file=sys.stderr)
                    return []

                # Check magic numbers
                header_magic = data[0:4]
                footer_magic = data[-4:]

                if header_magic != self.MAGIC or footer_magic != self.MAGIC:
                    print("Warning: File may not be a valid Parquet file (missing magic numbers)", file=sys.stderr)

                # Add header magic
                self.sections.append(Section(
                    0, 4, SectionType.MAGIC_HEADER, "PAR1 Header", Color.MAGIC
                ))

                # Add footer magic
                self.sections.append(Section(
                    file_size - 4, file_size, SectionType.MAGIC_FOOTER, "PAR1 Footer", Color.MAGIC
                ))

                # Read footer metadata length (4 bytes before footer magic)
                footer_length = struct.unpack('<I', data[-8:-4])[0]

                # Add footer length section
                self.sections.append(Section(
                    file_size - 8, file_size - 4, SectionType.FOOTER_LENGTH,
                    f"Footer Length ({footer_length} bytes)", Color.FOOTER
                ))

                # Calculate metadata start
                metadata_start = file_size - 8 - footer_length

                if metadata_start < 4:
                    print("Warning: Invalid footer length", file=sys.stderr)
                    metadata_start = 4

                # Add footer metadata section
                self.sections.append(Section(
                    metadata_start, file_size - 8, SectionType.FOOTER_METADATA,
                    "Footer Metadata (Thrift)", Color.METADATA
                ))

                # Try to parse column chunks with pyarrow first
                parsed_columns = False
                if HAS_PYARROW:
                    parsed_columns = self.parse_with_pyarrow(file_size)

                # Fallback to Thrift parsing if pyarrow not available
                if not parsed_columns:
                    metadata_bytes = data[metadata_start:file_size - 8]
                    self.column_chunks = self.parse_column_metadata(metadata_bytes)

                    if self.column_chunks:
                        for chunk in self.column_chunks:
                            color = Color.COLUMNS[chunk.column_index % len(Color.COLUMNS)]
                            self.sections.append(Section(
                                chunk.file_offset,
                                chunk.file_offset + chunk.total_compressed_size,
                                SectionType.COLUMN_CHUNK,
                                f"{chunk.column_name}",
                                color,
                                chunk.column_index
                            ))
                    else:
                        # Fallback if we couldn't parse columns
                        if metadata_start > 4:
                            self.sections.append(Section(
                                4, metadata_start, SectionType.DATA_PAGE,
                                "Row Groups & Column Data", Color.DATA
                            ))

                # Sort sections by start position
                self.sections.sort(key=lambda s: s.start)

                return self.sections

        except Exception as e:
            print(f"Error analyzing file: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            return []

    def get_section_at(self, offset: int) -> Section:
        """Get the section at a given offset."""
        for section in self.sections:
            if section.start <= offset < section.end:
                return section
        return Section(offset, offset + 1, SectionType.UNKNOWN, "Unknown", Color.DATA)


def hexdump(file_path: str, bytes_per_line: int = 16, no_color: bool = False):
    """
    Print hexdump of a Parquet file with structure-aware coloring.

    Args:
        file_path: Path to the file to dump
        bytes_per_line: Number of bytes to display per line
        no_color: Disable colored output
    """
    if no_color:
        Color.disable()

    # Analyze file structure
    analyzer = ParquetAnalyzer(file_path)
    sections = analyzer.analyze()

    if sections:
        print(f"{Color.BOLD}Parquet File Structure:{Color.RESET}")
        for section in sections:
            size = section.end - section.start
            print(f"  {section.color}[0x{section.start:08x}-0x{section.end:08x}] "
                  f"{section.name} ({size} bytes){Color.RESET}")
        print()

    try:
        with open(file_path, 'rb') as f:
            offset = 0
            current_section = None

            while True:
                chunk = f.read(bytes_per_line)
                if not chunk:
                    break

                # Get section for this offset
                section = analyzer.get_section_at(offset)

                # Print section header if changed
                if current_section is None or current_section.start != section.start:
                    if current_section is not None:
                        print()
                    print(f"{Color.BOLD}{section.color}=== {section.name} ==={Color.RESET}")
                    current_section = section

                # Determine color for each byte
                byte_colors = []
                for i in range(len(chunk)):
                    byte_offset = offset + i
                    byte_section = analyzer.get_section_at(byte_offset)
                    byte_colors.append(byte_section.color)

                # Print offset
                print(f"{Color.OFFSET}{offset:08x}{Color.RESET}  ", end="")

                # Print hex values with colors
                for i, byte in enumerate(chunk):
                    color = byte_colors[i]
                    print(f"{color}{byte:02x}{Color.RESET} ", end="")
                    if i == 7:  # Add extra space in the middle
                        print(" ", end="")

                # Pad if line is incomplete
                padding_count = bytes_per_line - len(chunk)
                print(" " * (3 * padding_count), end="")
                if len(chunk) <= 8:
                    print(" ", end="")

                # Print ASCII representation with colors
                print(" |", end="")
                for i, byte in enumerate(chunk):
                    color = byte_colors[i]
                    if 32 <= byte <= 126:  # Printable ASCII range
                        print(f"{color}{chr(byte)}{Color.RESET}", end="")
                    else:
                        print(f"{color}.{Color.RESET}", end="")
                print("|")

                offset += len(chunk)

            print(f"{Color.OFFSET}{offset:08x}{Color.RESET}")

    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.", file=sys.stderr)
        sys.exit(1)
    except PermissionError:
        print(f"Error: Permission denied reading '{file_path}'.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Display hexdump of a Parquet file with structure-aware coloring.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s data.parquet
  %(prog)s data.parquet -n 8
  %(prog)s data.parquet --no-color

Color Legend:
  Magenta     - Magic numbers (PAR1)
  Green       - Footer metadata (Thrift encoded)
  Cyan        - Footer length
  Various     - Each column chunk in different color
        """
    )
    parser.add_argument(
        'file',
        help='Parquet file to dump'
    )
    parser.add_argument(
        '-n', '--bytes-per-line',
        type=int,
        default=16,
        metavar='N',
        help='Number of bytes per line (default: 16)'
    )
    parser.add_argument(
        '--no-color',
        action='store_true',
        help='Disable colored output'
    )

    args = parser.parse_args()

    if args.bytes_per_line < 1:
        print("Error: bytes-per-line must be at least 1", file=sys.stderr)
        sys.exit(1)

    hexdump(args.file, args.bytes_per_line, args.no_color)


if __name__ == '__main__':
    main()
