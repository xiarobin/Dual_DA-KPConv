# PLY reader/writer adapted from Hugues THOMAS - 10/02/2017
import sys

import numpy as np

ply_dtypes = dict([
    (b'int8', 'i1'),
    (b'char', 'i1'),
    (b'uint8', 'u1'),
    (b'uchar', 'u1'),
    (b'int16', 'i2'),
    (b'short', 'i2'),
    (b'uint16', 'u2'),
    (b'ushort', 'u2'),
    (b'int32', 'i4'),
    (b'int', 'i4'),
    (b'uint32', 'u4'),
    (b'uint', 'u4'),
    (b'float32', 'f4'),
    (b'float', 'f4'),
    (b'float64', 'f8'),
    (b'double', 'f8')
])


def read_ply(filename):
    with open(filename, 'rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError(f'{filename}: invalid PLY signature')
        fmt = stream.readline().split()
        formats = {b'binary_little_endian': '<', b'binary_big_endian': '>'}
        if len(fmt) < 2 or fmt[1] not in formats:
            raise ValueError(f'{filename}: expected a binary PLY point cloud')
        ext = formats[fmt[1]]
        count = None
        properties = []
        for line in stream:
            fields = line.split()
            if fields == [b'end_header']:
                break
            if fields[:1] == [b'element']:
                if len(fields) != 3 or fields[1] != b'vertex':
                    raise ValueError(f'{filename}: only point clouds are supported')
                count = int(fields[2])
            elif fields[:1] == [b'property']:
                if len(fields) != 3 or fields[1] not in ply_dtypes:
                    raise ValueError(f'{filename}: invalid vertex property')
                properties.append((fields[2].decode(), ext + ply_dtypes[fields[1]]))
        else:
            raise ValueError(f'{filename}: incomplete PLY header')
        if not count or count < 0 or not properties:
            raise ValueError(f'{filename}: expected a nonempty point cloud')
        cloud = np.fromfile(stream, dtype=properties, count=count)
        if len(cloud) != count:
            raise ValueError(f'{filename}: truncated point cloud')
        return cloud


def write_ply(filename, field_list, field_names):
    fields = field_list if isinstance(field_list, (tuple, list)) else [field_list]
    columns = [col for item in fields for col in np.asarray(item).reshape(len(item), -1).T]
    if len(columns) != len(field_names) or len({len(c) for c in columns}) != 1:
        raise ValueError("Expected one name per field and the same length for each field")
    dtype = [(name, col.dtype.newbyteorder("=")) for name, col in zip(field_names, columns)]
    data = np.empty(len(columns[0]), dtype=dtype)
    header = ["ply", f"format binary_{sys.byteorder}_endian 1.0", f"element vertex {len(data)}"]
    for (name, dt), col in zip(dtype, columns):
        if dt.name.encode() not in ply_dtypes:
            raise ValueError(f"Unsupported PLY type {dt.name}")
        header.append(f"property {dt.name} {name}")
        data[name] = col
    header.append("end_header")
    filename = str(filename)
    with open(filename if filename.endswith(".ply") else filename + ".ply", "wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        data.tofile(stream)
    return True
